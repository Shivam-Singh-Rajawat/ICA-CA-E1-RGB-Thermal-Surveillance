# RGB-Thermal Surveillance

Multimodal pedestrian detection research on LLVIP. Two experiments are organized separately.

| Experiment | Architecture | Official test mAP50 | Official test mAP50-95 | Parameters |
|---|---|---:|---:|---:|
| [ICA-CA E1](ICA-CA-E1/) | Dual YOLOv5 + RCA | 97.28% | 63.00% | 120.38M |
| [ICA-CA E2](ICA-CA-E2/) | Dual YOLO11 + RCA | 90.72% | 55.17% | 65.75M |

- [E1 documentation](ICA-CA-E1/README.md)
- [E2 documentation](ICA-CA-E2/README.md)
- [E2 comparison results](ICA-CA-E2/results/comparison.csv)

E1 remains the accuracy leader; E2 reduces parameters by 45.38%. E2 is currently a partial archive: full checkpoint and HPC source transfer pending. Existing main and ica-ca-e2 branches retain their original history and layout. Dataset files and credentials are excluded. Run experiment-specific scripts from their respective directories; relocation has not been runtime-tested.
