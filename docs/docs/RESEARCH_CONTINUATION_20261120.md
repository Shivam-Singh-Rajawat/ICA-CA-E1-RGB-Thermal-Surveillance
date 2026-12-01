# ICA-CA E1 — Research continuation and GPU recovery (20 Nov 2026)

## Frozen college-submission results (DO NOT CHANGE)
- LLVIP one-class pedestrian RGB/thermal detection; 10,823 train, 1,202 internal validation, 3,463 original test pairs.
- The frozen strict-v3 E1 and ICAFusion baseline were trained for 60 epochs at 640x640, batch 8, then evaluated on the LLVIP official test split.
- E1 test mAP50-95 0.6299837216007902; baseline 0.6255461759445602: difference +0.00443754565623 (+0.44375 percentage points). E1 test mAP50 0.9728391504994853; baseline 0.9666824802692574.
- Frozen E1 best checkpoint 241500093 bytes, SHA256 ee0eb33a9af98d55a6095fc8fd1df63a197850129c053472707c16a63d25ddd8. Baseline best checkpoint 241233421 bytes, SHA256 06ae19405c1d734e37cfa5fdc958fcd0bd0a78680fdb1a8c88669d9cec44638c.
- Audited checkpoint parameters: E1 120384154; baseline 120251994; added P5 gate 132160. Both detect exactly one class.

## New seed-42 status — failure verified from HPC PBS and logs
- Jobs 47588.mgmt01 (ICA_CA_E1_SEED42) and 47589.mgmt01 (ICAFUS_BASE_SEED42) were submitted at Nov 20 ~12:08 IST.
- Both started on gpu02 and both ended in PBS state F with Exit_status=1, before any useful training epoch, because torch.OutOfMemoryError on CUDA GPU 0 (79.18 GiB total; only ~16.62 MiB free). Another process used ~74.74 GiB. Do NOT report these runs as completed or statistically interpretable.
- Failed-run directories and logs are evidence. Never delete or overwrite them. Original college-submission checkpoints are separate and intact.
- On Nov 20 PBS showed gpu01 and gpu02 each with eight of eight GPUs assigned. An attempted hold of baseline job was too late because it had already failed.
- No new seed42 or seed123 training has been successfully completed.

## Corrective action and next experiment
- Diagnostic PBS job 47593.mgmt01, named ICA_GPU_PROBE, was submitted to gpu queue with one GPU, one CPU, 4GB memory, five minute maximum walltime. Status last verified: Q, waiting for GPU. It logs CUDA_VISIBLE_DEVICES, PBS_GPUFILE and GPU free memory. Never submit a duplicate diagnostic; check its jobid and output first.
- Only retry once job 47593 has completed and verified which GPU the PBS allocation actually exposes. If scheduler does not bind to an allocated GPU, do not select an arbitrary GPU by index; escalate to HPC administrator.
- Build a preflight-gated nonrerunnable retry with matching seed 42, batch8, epochs60, same hyperparameters/data/initial weights and isolated fresh run name *_SEED42_R1. Abort before model loading if the assigned GPU lacks adequate free VRAM (e.g. 40+ GiB), or if mapping cannot be verified. Preserve failed directories.
- Do not change the training batch size or architecture for a matched comparison. Do not queue seed123 until the seed42 pair is stable.

## External validation and statistical protocol
- Candidate: KAIST Multispectral Pedestrian Detection Benchmark (Hwang et al., CVPR 2015), https://soonminhwang.github.io/rgbt-ped-detection/ . Its ~95k paired 640x480 RGB/thermal images were captured from moving vehicles in day and night scenes; annotation labels include person, people and cyclist. Use person as the target; keep ambiguous/group/cyclist annotations as explicit ignore or separate categories according to the chosen benchmark protocol, never silently count ignored cases as background.
- Official preview dataset 1.44 GB and full dataset 36.32 GB are listed on that page. License default CC BY-NC-SA 4.0 unless a file header declares otherwise: https://github.com/SoonminHwang/rgbt-ped-detection/blob/master/LICENSE.md. Follow research/noncommercial and attribution requirements.
- Freeze both LLVIP-trained best checkpoints. Use the same KAIST split, annotation sanitation, confidence/NMS/IoU thresholds, RGB-thermal alignment, letterboxing and one-class mapping for both models. No KAIST tuning before reporting zero-shot transfer.
- For paired uncertainty, save per-image predictions and per-image ground truths; aggregate-only current strict-v3 JSON is insufficient for a paired bootstrap AP confidence interval. Predetermine bootstrap unit and avoid temporally correlated video frames masquerading as independent images.
- A focused ablation should compare baseline fusion against residual channel attention only at P5 (current E1), and if resources permit P4/P3 placement under equal training settings. Do not claim causal ablation until these actually run.

## Monitoring
- qstat -u shivam.15279 ; qstat -fx 47593.mgmt01
- tail -n 50 ~/ICA-CA-E1/strict-v3/validation-v1/gpu_probe_20261120.log
- Do not release intentionally held old jobs 47173.mgmt01 or 47174.mgmt01.
