# ICA-CA E1 — RGB + Thermal Pedestrian Detection (College Demo)

THIS is the simple VS Code workspace for the actual strict-v3 E1 experiment. No retraining was performed.

## Open these files in front of your professor
1. train.py — original dual-stream training source
2. models/common.py — our E1P5Fusion / residual channel attention implementation
3. models/transformer/ica_ca_e1.yaml — our modified model architecture
4. models/transformer/yolov5l_Transfusion_LLVIP.yaml — original ICAFusion baseline architecture
5. test.py — original inference/testing source
6. webcam_test.py — original ICA-CA E1 webcam demo, single visible RGB camera view
7. evaluation/evaluate_official.py — strict-v3 evaluation script
8. evaluation/comparison.csv — real official-test metrics
9. runs/E1/results.csv and runs/Baseline/results.csv — 60 epochs of training evidence
10. checkpoints/ICA_CA_E1_best.pt and checkpoints/ICAFusion_baseline_best.pt — best frozen weights
11. training/train_e1.pbs — exact original HPC E1 training command
12. presentation/ — PowerPoint slides

## Architecture
RGB + IR input -> separate feature streams -> P3/P4 TransformerFusionBlock -> P5 E1P5Fusion (original TransformerFusionBlock followed by residual channel attention) -> original multiscale YOLO detection head -> person boxes.
The extra P5 channel attention uses global average pooling, reduction 16, two pointwise convolutions, tanh gate and residual scaling, zero initialized to start as an identity.
This adds 132,160 trainable parameters; E1 120,384,154 parameters versus baseline 120,251,994. See docs/ARCHITECTURE_AND_PARITY_AUDIT.md for proof and caveats.

## Frozen official LLVIP results
Both models 60 epochs; batch 8; image 640; split 10,823 train, 1,202 val, 3,463 official-test aligned image pairs.

Metric                ICAFusion     ICA-CA E1
mAP@50                96.6682%     97.2839%
mAP@50-95             62.5546%     62.9984%
Precision             96.075%      96.657%
Recall                93.821%      93.736%
F1                    94.935%      95.174%
False Positives       318          269

Delta mAP@50-95 = +0.4438 percentage points (single seed; not statistically established).
E1 recall slightly lower, measured latency about 10.83% greater.
Do not claim evaluated performance on live webcam or external KAIST.

## Windows demo
In a terminal open in this folder:
powershell -ExecutionPolicy Bypass -File .\SETUP_WINDOWS.ps1
powershell -ExecutionPolicy Bypass -File .\RUN_PAIRED_IMAGES.ps1
powershell -ExecutionPolicy Bypass -File .\RUN_WEBCAM.ps1
The webcam shows ONE RGB view with ICA-CA E1 person detection boxes. Press Q to quit or S to save an image. For real aligned RGB+thermal inference, run RUN_PAIRED_IMAGES.cmd.

The normal laptop webcam is RGB ONLY: grayscale pseudo-thermal is not a real IR sensor, and it does not validate dual-sensor accuracy. CPU inference can be slow.
Python 3.11 environment, frozen checkpoint loading, real paired-image inference and a one-frame headless webcam path have passed. The continuous GUI webcam loop is not independently verified; CPU inference takes about 4-6 seconds per tested frame.

## Source and data
Original strict-v3 source files and frozen test metrics are copied intact. inference_engine.py supplies the two-stream model inference implementation; webcam_test.py is the single-window webcam wrapper. The separate thermal-only YOLO demo was deleted.
Full LLVIP dataset is already on D:/Thermal+RGB dataset/LLVIP and is not copied again. Four genuine paired test images are in samples/.
The strict GPU training scripts inside training/ refer to original HPC paths and cannot be run locally without dataset/environment updates.
All older research copies remain in the original OneDrive project and previously backed-up ZIPs.

## Download frozen trained checkpoints

The validated ICA-CA E1 and matched ICAFusion checkpoint files are stored with **Git LFS**, not normal Git blobs. To retrieve them:

```powershell
git lfs install
git clone https://github.com/Shivam-Singh-Rajawat/ICA-CA-E1-RGB-Thermal-Surveillance.git
cd ICA-CA-E1-RGB-Thermal-Surveillance
git lfs pull
```

The frozen weights are `checkpoints/ICA_CA_E1_best.pt` and `checkpoints/ICAFusion_baseline_best.pt`. Original LLVIP image datasets are deliberately excluded; download them from the LLVIP publisher. Do not interpret the RGB-webcam grayscale pseudo-thermal preview as validated dual-sensor thermal detection.

## HPC demo and manuscript preparation

The headless E1 PBS demo script is provided for the original HPC environment. It refuses execution unless exactly one CUDA GPU is visible. Confirm the cluster's approved physical GPU assignment mechanism with the administrator before use. The current E2 GPU assignment issue is separate and is not an E1 research result. The dated December 1 output files are demonstration images, not a new official evaluation.