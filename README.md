# Deepfake Video Detection Framework for Mitigating Misinformation and Impersonation Threats

Official code, trained model, and dataset split manifest for the paper **"Deepfake Video Detection Framework for Mitigating Misinformation and Impersonation Threats"**.

**Authors:** Dr. Shabir Ali, Ajay Kumar Yadav, Aditi Raj Mishra
School of Computer Science and Engineering, Galgotias University, Greater Noida, India

An explainable deepfake video screening system. It samples frames with OpenCV, detects and crops the face, scores each face with a two-stage fine-tuned Xception CNN (TensorFlow/Keras), aggregates frame scores into a video-level risk score, and explains the result with Grad-CAM. A local Flask dashboard lets you upload a video and inspect the verdict. Uploaded videos are deleted immediately after analysis.

## Results (held-out test set, 720 Celeb-DF v2 clips)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|---------:|----------:|-------:|---:|--------:|
| MobileNetV2 (frozen baseline) | 73.89% | 80.28% | 63.33% | 0.7081 | 0.8574 |
| **Proposed: fine-tuned Xception + hybrid aggregation + calibrated threshold** | **96.39%** | **96.39%** | **96.39%** | **0.9639** | **0.9930** |

Mean inference time is about 1.19 s per video at 15 sampled frames. See the paper for the full ablation, ROC analysis and sampling-density study.

## Repository contents

| Path | Description |
|------|-------------|
| `app.py` | Flask application: frame sampling, face detection, inference, score aggregation, Grad-CAM |
| `templates/index.html` | Web dashboard (upload form, verdict, per-frame chart, Grad-CAM view) |
| `dataset_manifest.csv` | Train/validation/test split manifest used in the paper |
| `deepfake_cnn.keras` | Trained model (~150 MB), see **Get the trained model** below |
| `requirements.txt` | Python dependencies |

## Get the trained model

The model file is about 150 MB, which exceeds GitHub's 100 MB per-file limit for normal commits, so it is distributed as a release asset:

https://github.com/AKY-7/deepfake-video-detection/releases/download/v1.0/deepfake_cnn.keras (Releases -> `v1.0` -> `deepfake_cnn.keras`)

Download it and place it in the repository root, next to `app.py`:

```
deepfake-video-detection/
├── app.py
├── deepfake_cnn.keras   <- here
└── ...
```

## Setup

```bash
git clone https://github.com/AKY-7/deepfake-video-detection.git
cd deepfake-video-detection
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The paper's models were trained with Python 3.13 / TensorFlow 2.21 on an NVIDIA Tesla T4, and the dashboard was tested with Python 3.11, Flask and OpenCV 4.14 on Windows 11 (CPU only).

## Run the web app

```bash
python app.py
```

Open http://127.0.0.1:5000 and upload an `.mp4`, `.avi`, or `.mov` file (max 50 MB). The page loads Chart.js from a CDN, so an internet connection is needed to see the per-frame chart.

## How inference works

1. Up to 15 frames are sampled at a uniform stride across the video.
2. A Haar cascade detects the largest face in each frame; the face is cropped with 6% inner padding and resized to 224x224 (approximating the tight MTCNN crops used in training). Frames without a face are skipped.
3. The Xception model outputs a per-face authenticity probability `p`; the manipulation score is `1 - p`.
4. The video score is `0.6 * mean + 0.4 * mean(top-3)` of the per-frame manipulation scores.
5. The video is flagged as manipulated when the score reaches the decision threshold `OPTIMAL_THRESHOLD = 84.14%` (tau* = 0.8414), calibrated on the 780-clip validation ROC curve with Youden's J statistic. This is the operating point behind the 96.39% test accuracy reported in the paper.
6. Grad-CAM is computed on the most suspicious frame and shown next to the face crop.

## Dataset and split manifest

Experiments use **Celeb-DF (v2)** (Li et al., CVPR 2020). Original release: https://github.com/yuezunli/celeb-deepfakeforensics. The copy used for training was the Kaggle mirror `reubensuju/celeb-df-v2`.

The raw videos are **not** included, because of dataset license terms and file size. `dataset_manifest.csv` contains 6,000 clips (3,000 real, 3,000 fake) and the exact split used (random seed 42):

| Split | Clips | Real | Fake | Source videos |
|-------|------:|-----:|-----:|--------------:|
| train | 4,500 | 2,250 | 2,250 | 2,918 |
| val | 780 | 390 | 390 | 506 |
| test | 720 | 360 | 360 | 466 |

No source video appears in more than one split, so there is no video-level leakage between train, validation and test.

| Column | Meaning |
|--------|---------|
| `clip_id` | Unique clip identifier |
| `source_video` | Original Celeb-DF video the clip comes from |
| `video_path` | Path on the training machine (a Colab cache path); match files by `source_video` instead |
| `label` | `real` or `fake` |
| `y` | Numeric label: 1 = real, 0 = fake |
| `split` | `train`, `val` or `test` |
| `window_idx` | Index of the temporal window within the source video |
| `total_windows` | Number of windows taken from that source video |

## Limitations

This is an automated screening tool based on sampled facial regions. Results are intended to assist human reviewers and are not definitive forensic proof. The system analyses visual facial regions only, so it does not handle videos without visible faces, audio deepfakes, or audio-visual desynchronization. It was evaluated on Celeb-DF (v2) only, and at low real-world deepfake prevalence the decision threshold should be treated as an adjustable triage setting. See Section VII of the paper.

## License

Released under the MIT License. See [LICENSE](LICENSE). The Celeb-DF (v2) dataset is governed by its own license.

## Citation

```
A. K. Yadav, S. Ali, and A. R. Mishra, "Deepfake Video Detection Framework for
Mitigating Misinformation and Impersonation Threats," School of Computer Science
and Engineering, Galgotias University, 2026.
```
