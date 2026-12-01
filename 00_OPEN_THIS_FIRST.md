# ICA-CA E1 — code walkthrough for a college presentation

Open this folder directly in VS Code.

OPEN IN THIS ORDER:
1. train.py — original actual model training source.
2. models/transformer/ica_ca_e1.yaml — E1 network configuration.
3. models/common.py — original E1P5Fusion and residual channel-attention classes.
4. models/transformer/yolov5l_Transfusion_LLVIP.yaml — ICAFusion baseline.
5. test.py — original model testing source.
6. webcam_test.py — single-window webcam demo using the original ICA-CA E1 trained checkpoint.
7. inference_engine.py — actual 2-input preprocessing, model load, NMS and drawing.
8. evaluation/comparison.csv — official test accuracy comparison.
9. runs/E1/results.csv and runs/Baseline/results.csv — recorded training curves.
10. evaluation/evaluate_official.py — exact frozen evaluation wrapper.
11. checkpoints/ICA_CA_E1_best.pt — SHA-256 verified E1 best checkpoint.
12. presentation/ — PowerPoint deck.

TO INSTALL ON WINDOWS (Python 3.11):
    powershell -ExecutionPolicy Bypass -File .\SETUP_WINDOWS.ps1

TO TEST REAL PAIRED RGB/THERMAL SAMPLE IMAGES:
    powershell -ExecutionPolicy Bypass -File .\RUN_PAIRED_IMAGES.ps1

TO OPEN THE ORIGINAL WEBCAM DEMO (ONE VISIBLE RGB SCREEN):
    .\RUN_WEBCAM.cmd

Press Q to quit; S to save a screenshot. The ICA-CA E1 model uses two inputs internally, but a normal laptop webcam supplies RGB only. Its grayscale-derived second input is NOT genuine thermal sensing. For true aligned RGB + thermal testing use RUN_PAIRED_IMAGES.cmd. The webcam can still lag on CPU.
The verified mAP numbers refer exclusively to aligned LLVIP RGB + infrared pairs.
All training source and frozen research metrics are unmodified copies.

VERIFIED EXAMPLE: evaluation/VERIFIED_real_RGB_thermal_detection.jpg
PREVIOUS TESTS: The original single-view webcam script successfully processed a camera frame using the ICA-CA E1 checkpoint. A paired LLVIP RGB/IR sample also produced 2 person boxes. These tests do not imply reliable thermal-only detection from the webcam.
THERMAL YOUTUBE VIDEO: Filming a monitor with a normal RGB webcam does not create real thermal camera input. A thermal-only YouTube clip lacks a synchronized aligned RGB stream. Detection may occur but is not a validated fusion test.
Local test log: evaluation/LOCAL_RUNTIME_CHECK_2026-11-21.txt
