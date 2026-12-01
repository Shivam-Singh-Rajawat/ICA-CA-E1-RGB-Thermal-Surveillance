# ICA-CA E1 — Post-Experiment Validation Roadmap

This is a research-quality improvement plan, **not a log of completed experiments**. All listed tasks require new evidence before their outcomes may be reported.

## Highest-priority checks

### P0. Confirm the implementation and scientific claim

- Inspect the actual diff between the E1 architecture/configuration and the ICAFusion baseline.
- Identify exactly which components were added, removed, frozen or reparameterized.
- Check training parity (optimizer, data augmentation, seeds, pretrained weights, image size, epoch count, batch size, sampler, learning-rate schedule, preprocessing and stopping/checkpoint rules).
- Record compute/model size (parameters, FLOPs, memory use), not only detection accuracy.
- Verify both variants use the same evaluation thresholds and paired data ordering.
- Keep the frozen run and its original result files unchanged.

**Acceptance:** A reproducible architecture diagram, code diff, and an experimentally supportable statement of the proposed contribution.

### P1. Multi-seed repeatability

- Run at least three paired seeds for E1 and baseline, with all other settings matched.
- Keep the validation-only checkpoint selection rule; do not select variants on official-test performance.
- Report mean and standard deviation for validation and an appropriately independent held-out evaluation.
- Track per-run difference, GPU-hours and any failed or retried jobs.
- Avoid reporting a statistically significant benefit without a valid uncertainty method.

**Acceptance:** A six-run matched comparison with run metadata, selected checkpoints and variability estimates. Given prior LLVIP test exposure, prefer an independent test dataset for final confirmatory claims.

### P2. Independent external evaluation

- Evaluate on a genuinely independent RGB–thermal dataset where licensing, pairing, class definitions and annotation formats permit a fair comparison.
- Decide and freeze annotation mapping, confidence settings and failure criteria before observing the external results.
- Disclose domain shifts such as camera calibration, scene type, resolution, lighting, weather and season.

**Acceptance:** Reproducible cross-dataset table and a clear limitations discussion. Do not mislabel the already-seen LLVIP official test as globally untouched.

## Useful additional analysis

### P3. Error cases and paired uncertainty

- Save per-image and per-detection predictions for both frozen checkpoints with matching image IDs and confidence thresholds.
- Inspect missed detections, duplicated boxes, false alarms, overlapping thermal/RGB objects and low-light scenes.
- When legally usable per-image outputs exist, calculate paired bootstrap confidence intervals for the difference in the target metric, re-evaluating AP over each bootstrap sample. Do not bootstrap two aggregate AP values.
- Separate qualitative examples from statistically representative aggregate conclusions.

**Acceptance:** Verified error-case figure grid plus defensible uncertainty estimates.

### P4. Ablation and architectural attribution

- Evaluate baseline, ICA-only, CA-only and ICA+CA variants if those are the actual components supported by code.
- Keep matched seeds, model weights, training conditions and validation checkpoint rules.
- Determine whether extra complexity improves performance consistently, and whether gains justify added inference cost.

**Acceptance:** An ablation table with actual trained/evaluated models; no extrapolation from the single E1 run.

### P5. Deployment and efficiency validation

- Benchmark both frozen models on the same device without competing GPU loads.
- Include warm-up, repeated timing windows, preprocessing, inference, NMS, total latency, peak VRAM and throughput.
- Measure end-to-end paired-camera synchronization and data ingestion if the intended deployment is surveillance.
- Distinguish measured runtime from extrapolated 1000 / latency FPS.

**Acceptance:** Repeatable timing protocol and latency distribution (e.g. median, p95), with device/driver versions.

## Current interpretation ceiling

The verified 18 Nov strict-v3 run gives **+0.4438 percentage points mAP50–95** and **+0.6157 points mAP50** for E1 on LLVIP test, with marginally lower recall and approximately **10.83% higher observed inference-plus-NMS latency**. This may be reported as a single-run result, not as strong evidence of general superiority.

## Suggested next deliverable

A complete paper-ready experimental package should include: model-diff and block diagram, matched multi-seed protocol, an external evaluation, a controlled ablation, paired failure-case figures, honest uncertainty estimates, plots/tables and explicit limitations. Do not start extra GPU runs without ensuring scientific necessity, resource availability and no duplicate PBS jobs.
