# Deepfake Video Detection Framework for Mitigating Misinformation and Impersonation Threats

Local, explainable deepfake video screening pipeline combining uniform temporal sampling, untrimmed (0%) OpenCV Haar facial ROI alignment, two-stage fine-tuned Xception classification, validation ROC threshold calibration ($\tau^{*} = 0.2517$), and logit-gradient Grad-CAM visual attribution inside a privacy-preserving Flask dashboard.

## Repository Contents

* `app.py` — Local Flask forensic screening web application (0% Haar ROI crop, embedded `[-1, 1]` rescaling, hybrid `0.6 * Mean + 0.4 * Top-3` scoring at $\tau^{*} = 0.2517$, logit-gradient Grad-CAM overlay, and automatic UUID file deletion).
* `train_eval.py` — Reproducible two-stage Xception training, validation Youden calibration, and evaluation pipeline.
* `manifests/dataset_manifest.csv` — Leak-free, actor-disjoint, target-source-disjoint, and window-matched Celeb-DF (v2) split manifest (`1,600` train / `138` validation / `154` held-out test clips, completely disjoint from the official 518-video test list).
* `results/val_video_predictions.csv` — Full 138-clip validation predictions used to calibrate $\tau^{*} = 0.25166$ (`0.2517`) via Youden's $J$ statistic.
* `results/test_set_video_predictions.csv` — Held-out test set video predictions (`V1` Frozen MobileNetV2, `V2/V2'` Fine-Tuned Xception Mean, `V3/V4` Fine-Tuned Xception Hybrid).
* `results/official_518_predictions.csv` — Predictions on the official 518-video Celeb-DF (v2) test benchmark (`List_of_testing_videos.txt`).
* `results/compression_predictions.csv` — Full held-out test set predictions across `c0` (original), H.264 `c23`, and H.264 `c40` recompression.
* `results/splicing_results.csv` — Controlled cross-identity partial splicing comparison (`k = 3/15` and `k = 5/15` fake frames) with 95% bootstrap confidence intervals.
* `results/roi_parity.csv` — Bounding-box IoU and classification parity between 0%-trimmed Haar, 6%-trimmed Haar, and MTCNN crops (`160`-clip subset).
* `results/sampling_sensitivity.csv` — Validation/test ROC-AUC and local CPU latency across sampled frame counts $N_{\max} \in \{3, 5, 10, 15, 20, 30\}$.
* `results/gradcam_faithfulness.csv` — 50-crop progressive-blur deletion and insertion AUC scores comparing logit Grad-CAM, centered Gaussian, and uniform random maps.
* `results/experiment_summary.txt` — Complete console log of dataset audits, 3-seed backbone comparisons, ablations, splicing tests, and Grad-CAM faithfulness baselines.

## Dataset & Leak-Free Split Protocol

Experiments use the **Celeb-DF (v2)** dataset (accessed via the verified Kaggle mirror `reubensuju/celeb-df-v2`, matching the 890 authentic and 5,639 manipulated videos of the official release):
1. **Official 518-Video Exclusion:** All 518 official test videos and all target real videos (`idA_NNNN`) underlying official test fakes are excluded prior to building training/validation splits (`0` overlap).
2. **Actor & Target-Source Disjointness:** The 58 celebrity identities are partitioned into `33` training, `11` validation, and `14` test identities. Every fake clip `idA_idB_NNNN` is assigned exclusively to the split containing its target source video `idA_NNNN` and both identities `{idA, idB}`.
3. **Matched Temporal Windows:** Clips are balanced 1:1 across temporal quarters $w \in \{0, 1, 2, 3\}$ (`200` per window per class in training).

## Key Verified Results

| Benchmark / Protocol | Accuracy | Precision | Recall | F1-Score | ROC-AUC (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Held-Out Leak-Free Test (`N = 153`, $\tau^{*} = 0.2517$) | 83.01% | 80.49% | 86.84% | 0.8354 | 0.9115 [0.8628, 0.9538] |
| Official 518-Video Test List (`N = 518`, $\tau^{*} = 0.2517$) | 86.10% | 89.41% | 89.41% | 0.8941 | 0.9245 [0.8988, 0.9475] |
| 3-Seed Fine-Tuned Xception (`seeds 42, 100, 2026`) | 85.40% ± 1.72% | --- | --- | --- | 0.9284 ± 0.0122 |

## Quickstart (Local Deployment)

1. Download `deepfake_cnn.keras` from the **Releases** tab of this repository and place it in the root directory alongside `app.py`.
2. Install dependencies and launch the local Flask server:
   ```bash
   pip install flask tensorflow opencv-python numpy
   python app.py
