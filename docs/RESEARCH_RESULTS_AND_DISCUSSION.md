# ICA-CA E1 versus ICAFusion: Strict-v3 LLVIP Results and Discussion

**Status:** Both 60-epoch training runs and both official-test evaluations completed successfully on 18 November 2026. This is an evidence-grounded draft for a paper, not a claim of publication-level statistical significance.

## Experimental protocol

The evaluation compares ICA-CA E1 with an ICAFusion baseline under matched strict-v3 training conditions. The frozen selection record confirms 10,823 RGB–thermal training pairs, 1,202 internal-validation pairs and 3,463 official LLVIP test pairs. Both models completed 60 epochs with batch size 8 and image size 640. Their best checkpoints were selected by internal-validation mAP50–95 (ICA-CA E1, epoch 30; ICAFusion, epoch 41), and the selected checkpoint hashes were frozen before strict-v3 official testing.

The same evaluation script used 640-pixel inputs, batch size 1, CUDA device 0, half-precision inference, confidence threshold 0.001, and IoU threshold 0.5. In both cases it called the upstream evaluation function and recorded F1, precision, recall, mAP50, mAP50–95, true positives (TP), false positives (FP), and false negatives (FN). The exported results include the frozen selection manifest, training CSVs, two individual evaluation summaries, and the evaluation script.

**Important protocol caveat:** The strict-v3 test split was not used to select these two checkpoints, but earlier experiments in the broader project had already evaluated the official LLVIP test. Consequently, the official test was not globally unseen to the research project; the manuscript must not state otherwise.

## Quantitative official-test results

| Metric | ICA-CA E1 | ICAFusion baseline | E1 minus baseline |
|:--|--:|--:|--:|
| mAP50–95 (%) | **62.9984** | 62.5546 | **+0.4438 percentage points** |
| mAP50 (%) | **97.2839** | 96.6682 | **+0.6157 percentage points** |
| Precision (%) | **96.6567** | 96.0755 | +0.5812 percentage points |
| Recall (%) | 93.7364 | **93.8208** | -0.0843 percentage points |
| F1 (%) | **95.1742** | 94.9347 | +0.2394 percentage points |
| True positives | 7,782 | **7,789** | -7 |
| False positives | **269** | 318 | -49 |
| False negatives | 520 | **513** | +7 |
| Inference + NMS, ms/image | 26.2732 | **23.7065** | +2.5667 |

The observed total inference-plus-NMS time for E1 was approximately **10.83% higher** than for the baseline. These are timings from the recorded HPC runs, not a controlled deployment benchmark.

## Validation-selected checkpoints

| Metric | ICA-CA E1 | ICAFusion baseline |
|:--|--:|--:|
| Selected epoch (1-indexed) | 30 | 41 |
| Internal-validation mAP50–95 (%) | 64.7942 | 64.8967 |
| Internal-validation mAP50 (%) | 97.7088 | 97.9014 |

The baseline was slightly ahead on best internal-validation mAP50–95 by 0.1025 percentage points. E1 was slightly ahead on official-test mAP50–95 by 0.4438 percentage points. That ordering reversal illustrates why the very small single-run differences should not be overinterpreted.

## Discussion

The main observation is that ICA-CA E1 obtained a modest improvement in average precision on the LLVIP official test compared with the matched ICAFusion baseline. The E1 test mAP50–95 was 62.9984%, versus 62.5546% for the baseline, a difference of 0.4438 percentage points. mAP50 also increased by 0.6157 percentage points. Precision and F1 improved slightly.

The results show an apparent precision–recall trade-off rather than uniform superiority. In this evaluation, E1 produced 49 fewer false positives, equivalent to a 15.4% reduction relative to the baseline's count, but also had seven fewer true positives and seven more false negatives. Baseline recall exceeded E1 recall by 0.0843 percentage points. No claim is made here about subgroup-specific or real-world surveillance false-alarm reduction because no subgroup or operational validation is included in the current result files.

Accuracy improvements were accompanied by a speed cost. The recorded inference-plus-NMS time was 26.27 ms/image for E1 and 23.71 ms/image for ICAFusion. This difference should be reported as an observed benchmark under these evaluation conditions; repeatable timing measurements, warm-up, controlled GPU occupancy and deployment profiling are needed before claiming robust throughput differences.

These findings are consistent with E1 being a potentially useful accuracy-oriented variant, but do not establish that the architectural change caused a reliable improvement. Only one matched training run per model and one held-out split are presented. Multiple matched random seeds, paired uncertainty assessment based on per-image predictions, error-case inspection and a broader independent dataset would provide stronger evidence.

## Limitations and threats to validity

1. **Single-run variation:** No repeated-seed distribution, standard deviation or confidence interval is available. A 0.4438-point change is small enough that random variation may explain some or all of it.
2. **Test awareness in the larger project:** Earlier project experiments saw LLVIP official-test outcomes. Strict-v3 was validation-selected, but claims of completely unseen test data for the entire project are inappropriate.
3. **Dataset scope:** The present official evaluation covers LLVIP only. Generalization to different cameras, weather, domains and illumination regimes has not been established.
4. **Subgroup evidence:** No verified day/night, distance or occlusion-specific breakdown is included in these released summaries. Such claims require properly labeled subgroup analysis.
5. **Miss-rate metrics:** The upstream code hard-codes miss-rate fields to zero. The zeros are invalid measurements and must not be reported as results.
6. **Inference cost:** Timing comes from two sequential evaluation runs, not from a standardized multi-run hardware benchmark; GPU utilization, preprocessing and sustained real-time deployment remain unverified.
7. **Architectural attribution:** The present numerical result alone is not an ablation. Claims that a particular ICA or CA component creates the difference require isolating that component under matched settings.

## Proposed conclusion paragraph

On the strict-v3 LLVIP comparison, ICA-CA E1 achieved an official-test mAP50–95 of 63.00%, compared with 62.55% for a matched ICAFusion baseline, alongside modest improvements in mAP50, precision and F1. E1 reduced the measured false-positive count but was marginally worse on recall and exhibited higher recorded inference-plus-NMS latency. While the results are directionally positive for detection precision, they represent a small single-run difference. Additional paired, repeated-seed and cross-domain evaluations are required to establish robustness and the contribution of the proposed modification.

## Figure and evidence locations

- Training curves: analysis_reports/strict_v3_b8/validation_map50.png and validation_map5095.png.
- Official test comparisons: analysis_reports/strict_v3_b8/test_map50.png and test_map5095.png.
- Machine-readable metrics: analysis_reports/strict_v3_b8/comparison.json and comparison.csv.
- Original evaluation evidence: final_test_results/e1/.../strict_v3_eval_summary.json and final_test_results/baseline/.../strict_v3_eval_summary.json.
- Frozen selection: frozen_selection_v1.json.

**Research-integrity note:** Do not invent significance tests, confidence intervals, ablation outcomes, subgroup measurements or qualitative examples. Only include such results after generating and verifying the underlying evidence.
