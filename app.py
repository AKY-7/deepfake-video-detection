import os
import uuid
import base64
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB max limit
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = tf.keras.models.load_model('deepfake_cnn.keras', compile=False)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Pre-build logit-gradient Grad-CAM subgraph (Eqs. 7-8)
xception_base = model.get_layer('xception')
norm_layer = model.get_layer('norm_minus1_1')
drop_layer = model.get_layer('head_dropout')
prob_layer = model.get_layer('auth_prob')
last_conv_layer = xception_base.get_layer('block14_sepconv2_act')
grad_submodel = tf.keras.Model(
    inputs=xception_base.inputs,
    outputs=[last_conv_layer.output, xception_base.output]
)

# Decision threshold (in %) calibrated on the 138-clip validation ROC curve using
# Youden's J statistic: tau* = 0.2517 (see paper, Eq. 6 and Section V-A)
OPTIMAL_THRESHOLD = 25.17


def make_gradcam_heatmap(img_array):
    """Generates a pre-sigmoid logit Grad-CAM heatmap from Xception block14_sepconv2_act."""
    try:
        img_tensor = tf.cast(img_array, tf.float32)
        x_norm = norm_layer(img_tensor)
        with tf.GradientTape() as tape:
            conv_outputs, feat = grad_submodel(x_norm, training=False)
            tape.watch(conv_outputs)
            # Class 0 = fake, Class 1 = real -> pre-sigmoid manipulation logit z_fake
            p_auth = prob_layer(drop_layer(feat, training=False))
            p_clip = tf.clip_by_value(p_auth[:, 0], 1e-6, 1.0 - 1e-6)
            z_fake = -tf.math.log(p_clip / (1.0 - p_clip))

        grads = tape.gradient(z_fake, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception:
        return None


def encode_image_b64(bgr_img):
    _, buffer = cv2.imencode('.jpg', bgr_img)
    return base64.b64encode(buffer).decode('utf-8')


def analyze_video(video_path, num_frames=15):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = round(total_frames / fps, 2) if fps > 0 else 0

    meta = {
        "resolution": f"{width}x{height}",
        "fps": round(fps, 1),
        "duration": f"{duration}s",
        "total_frames": total_frames
    }

    if total_frames <= 0:
        cap.release()
        return None, meta

    step = max(1, total_frames // num_frames)
    faces_rgb = []
    faces_bgr = []
    frame_indices = []

    for frame_idx in range(0, total_frames, step):
        if len(faces_rgb) >= num_frames:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            # 0% inward trim (gamma = 0.00): untrimmed Haar bounding box (Eq. 1)
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(width, x + w), min(height, y + h)
            crop_bgr = cv2.resize(frame[y1:y2, x1:x2], (224, 224))
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            faces_bgr.append(crop_bgr)
            faces_rgb.append(crop_rgb)
            frame_indices.append(int(frame_idx))
    cap.release()

    if not faces_rgb:
        return None, meta

    # Model embeds Rescaling(1/127.5, offset=-1.0), accepting uint8 [0, 255] RGB directly
    preds = model.predict(np.asarray(faces_rgb, dtype=np.uint8), verbose=0).flatten()
    fake_probs = (1.0 - preds).tolist()

    # Hybrid Mean (0.6) + Top-3 Peak (0.4) Video Score Aggregation (Eqs. 3-5)
    mean_score = float(np.mean(fake_probs))
    top_k_score = float(np.mean(sorted(fake_probs, reverse=True)[:min(3, len(fake_probs))]))
    final_score = 0.6 * mean_score + 0.4 * top_k_score

    # Generate logit-gradient Grad-CAM visual explanation on the most suspicious frame
    peak_idx = int(np.argmax(fake_probs))
    peak_face_bgr = faces_bgr[peak_idx]
    peak_face_rgb = np.expand_dims(faces_rgb[peak_idx], axis=0)

    heatmap = make_gradcam_heatmap(peak_face_rgb)
    if heatmap is not None:
        heatmap_resized = cv2.resize(heatmap, (224, 224))
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        overlay_bgr = cv2.addWeighted(peak_face_bgr, 0.55, heatmap_colored, 0.45, 0)
    else:
        overlay_bgr = peak_face_bgr

    analysis = {
        "final_score": round(final_score * 100, 2),
        "mean_score": round(mean_score * 100, 2),
        "peak_score": round(max(fake_probs) * 100, 2),
        "analyzed_frames": len(faces_rgb),
        "frame_labels": [f"Frame {idx}" for idx in frame_indices],
        "frame_scores": [round(p * 100, 1) for p in fake_probs],
        "face_b64": encode_image_b64(peak_face_bgr),
        "gradcam_b64": encode_image_b64(overlay_bgr)
    }
    return analysis, meta


@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        file = request.files.get('video')
        if file and file.filename.lower().endswith(('.mp4', '.avi', '.mov')):
            temp_path = os.path.join(UPLOAD_FOLDER, f"{uuid.uuid4().hex}.mp4")
            file.save(temp_path)
            try:
                analysis, meta = analyze_video(temp_path)
                if analysis is None:
                    result = {"error": "No clear human faces detected in the sampled frames.", "meta": meta}
                else:
                    is_fake = analysis["final_score"] >= OPTIMAL_THRESHOLD
                    result = {
                        "filename": file.filename,
                        "is_fake": is_fake,
                        "label": "MANIPULATED / DEEPFAKE DETECTED" if is_fake else "AUTHENTIC VISUAL CONTENT",
                        "meta": meta,
                        **analysis
                    }
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
        else:
            result = {"error": "Unsupported format. Please upload an .mp4, .avi, or .mov video file."}
    return render_template('index.html', result=result)


if __name__ == '__main__':
    app.run(debug=False)
