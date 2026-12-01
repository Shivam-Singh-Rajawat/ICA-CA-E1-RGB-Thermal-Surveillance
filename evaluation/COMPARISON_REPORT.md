# ICA-CA E1 vs ICAFusion — LLVIP strict-v3 evaluation

Both models: 60 training epochs, matched batch 8, validation-selected checkpoints.
Official test: 3,463 paired RGB/thermal images, 640 pixels, evaluation batch 1.

| Metric | ICA-CA E1 | ICAFusion baseline | Difference (E1 minus baseline) |
|---|---:|---:|---:|
| TP | 7782.000 | 7789.000 | -7.000  |
| FP | 269.000 | 318.000 | -49.000  |
| FN | 520.000 | 513.000 | +7.000  |
| F1 | 95.174 | 94.935 | +0.239 pp |
| precision | 96.657 | 96.075 | +0.581 pp |
| recall | 93.736 | 93.821 | -0.084 pp |
| mAP50 | 97.284 | 96.668 | +0.616 pp |
| mAP50_95 | 62.998 | 62.555 | +0.444 pp |

## Validation selection

- ICA-CA E1: epoch 30, val mAP50-95 64.7942%, val mAP50 97.7088%
- ICAFusion baseline: epoch 41, val mAP50-95 64.8967%, val mAP50 97.9014%

## Caveats

Single-seed runs and one test split do not establish statistical significance.
Earlier project experiments evaluated the LLVIP official test; only strict-v3 checkpoint selection held it out.
Do not quote upstream miss-rate values, which are hard-coded zero.
GPU timings are not a statistically controlled deployment benchmark.
