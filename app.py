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

model = tf.keras.models.load_model('deepfake_cnn.keras')
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Decision threshold (in %) calibrated on the 780-clip validation ROC curve using
# Youden's J statistic: tau* = 0.8414 (see paper, Eq. 6 and Table IV)
OPTIMAL_THRESHOLD = 84.14

def make_gradcam_heatmap(img_array, full_model):
    """Generates a Grad-CAM heatmap from the fine-tuned Xception backbone."""
    try:
        xception_base = full_model.get_layer('xception')
        grad_model = tf.keras.Model(
            inputs=full_model.inputs,
            outputs=[xception_base.output, full_model.output]
        )
        img_tensor = tf.cast(img_array, tf.float32)
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(img_tensor, training=False)
            tape.watch(conv_outputs)
            # Class 0 = fake, Class 1 = real -> target fake probability (1 - pred)
            fake_score = 1.0 - preds[:, 0]

        grads = tape.gradient(fake_score, conv_outputs)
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
            # Slight inner crop to match tight MTCNN facial bounding box alignment
            pad = int(0.06 * w)
            x1, y1 = max(0, x + pad), max(0, y + pad)
            x2, y2 = min(width, x + w - pad), min(height, y + h - pad)
            crop_bgr = cv2.resize(frame[y1:y2, x1:x2], (224, 224))
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            faces_bgr.append(crop_bgr)
            faces_rgb.append(crop_rgb)
            frame_indices.append(int(frame_idx))
    cap.release()

    if not faces_rgb:
        return None, meta

    preds = model.predict(np.array(faces_rgb), verbose=0).flatten()
    fake_probs = (1.0 - preds).tolist()

    # Hybrid Mean (0.6) + Top-3 Peak (0.4) Video Score Aggregation
    mean_score = float(np.mean(fake_probs))
    top_k_score = float(np.mean(sorted(fake_probs, reverse=True)[:min(3, len(fake_probs))]))
    final_score = 0.6 * mean_score + 0.4 * top_k_score

    # Generate Grad-CAM visual explanation on the most suspicious frame
    peak_idx = int(np.argmax(fake_probs))
    peak_face_bgr = faces_bgr[peak_idx]
    peak_face_rgb = np.expand_dims(faces_rgb[peak_idx], axis=0)

    heatmap = make_gradcam_heatmap(peak_face_rgb, model)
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
    app.run(debug=True)