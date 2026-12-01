# ICA-CA E1 — Source-level architecture and parity audit

**Review date:** 18 November 2026.  
**Basis:** Locally exported `strict_v3_source_snapshot_20261118.tar.gz`, frozen selection manifest, both official-test summaries and both checkpoint binaries. This is source inspection, **not** independent reproduction.

## What changed relative to the matched ICAFusion baseline

The source snapshot includes `code/models/transformer/yolov5l_Transfusion_LLVIP.yaml` (upstream baseline) and `code/models/transformer/ica_ca_e1.yaml` (E1). Both define two visual/infrared streams, three fusion stages, and a shared YOLOv5-style multiscale detection head.

| Feature scale | Baseline | ICA-CA E1 | Code-level change |
|---|---|---|---|
| P3, layer 20, 256 channels | `TransformerFusionBlock` | `TransformerFusionBlock` | No module substitution |
| P4, layer 21, 512 channels | `TransformerFusionBlock` | `TransformerFusionBlock` | No module substitution |
| P5, layer 22, 1024 channels | `TransformerFusionBlock` | `E1P5Fusion` | Add residual channel attention after upstream fusion |
| YOLO detection head, layers 23–37 | Standard upstream head | Same listed YAML head | No listed head substitution |

E1P5Fusion inherits from TransformerFusionBlock. Its forward pass is effectively:

```python
fused = upstream_transformer_fusion([rgb_features, thermal_features])
output = residual_channel_attention(fused)
```

The attention block is defined in `code/models/common.py`, around lines 868–896 of the exported source:

```python
hidden = max(1, channels // 16)
pool = nn.AdaptiveAvgPool2d(1)
reduce = nn.Conv2d(channels, hidden, 1)
activate = nn.ReLU()
expand = nn.Conv2d(hidden, channels, 1)
gate = torch.tanh(expand(activate(reduce(pool(x)))))
output = x + x * gate
```

The expanded projection's weights and biases are **zero initialized**. This makes the initial gate zero, so the block starts as an identity map after upstream fusion. It is trainable and can later amplify or suppress fused feature channels through a bounded residual gate.

For P5, with 1024 channels and reduction=16, the gate has a hidden width of 64. The two 1×1 convolutions add **132,160 trainable parameters** (including biases) beyond the upstream fusion block, assuming the inspected class definition is the one instantiated by the checkpoint. This is an analytic parameter count for the added gate, **not** a full model parameter or FLOP measurement.

## Research contribution that source inspection supports

> E1 augments the highest-level (P5) cross-modal Transformer fusion output with a zero-initialized residual channel-attention refinement, while retaining the original P3/P4 Transformer fusion stages and listed detection head. The design allows learned reweighting of fused feature channels without initially changing the upstream P5 output.

Do **not** claim this is a novel general fusion paradigm, or that the added attention statistically causes better accuracy, without novelty review and controlled repeat/ablation experiments. The project name “ICA-CA” alone does not prove there are separately implemented ICA and CA branches; source inspection confirms the specific P5 residual attention module described above.

## Important configuration nuance

The source YAML declares `nc: 3` for E1 versus `nc: 1` for the baseline. However, the archived `code/train.py` constructs models with `nc` supplied from the selected dataset YAML (`Model(..., nc=nc, ...)`), overriding a differing architecture-YAML count. **The exported weight tensors and training logs have not yet been inspected at the layer level to independently confirm final detection class dimensions for both checkpoints.** Before presenting strict parity as exhaustively verified, perform that check from the stored checkpoint in a trusted runtime.

## Matched experiment evidence

- Split record: 10,823 train pairs; 1,202 internal-validation pairs; 3,463 official-test pairs.
- Both completed 60 epochs with training batch size 8 and nominal image size 640.
- Validation selection: E1 epoch 30 (mAP50–95 64.7942%); baseline epoch 41 (64.8967%).
- Both official tests used 3,463 paired images, 640 size, evaluation batch size 1, the same wrapper and the frozen weight hashes.
- Official-test mAP50–95: E1 **62.9984%**, baseline **62.5546%**, E1 difference **+0.4438 percentage points**.
- E1 recall is slightly lower, and recorded inference + NMS time is approximately 10.83% higher; these are single-run observations.
- Previous broader-project experiments already inspected LLVIP official test; strict-v3's validation-only checkpoint selection does not make it globally unseen.
- Upstream miss-rate values are hard-coded zero, so they are not legitimate results.

## Parity questions still open

1. Inspect checkpoint `model.yaml`, detection layer dimensions and `nc` in both exported weights, using the project's trusted PyTorch environment.
2. Compare exact recorded optimizers, augmentation/hyperparameters, data-loader seeds, learning-rate schedules, transfer initialization and preprocessing. The present exported handoff has training metrics and source but no complete `opt.yaml` or `hyp.yaml` files.
3. Confirm the precise E1 job command points to `ica_ca_e1.yaml` and baseline to `yolov5l_Transfusion_LLVIP.yaml`; the config presence alone is not proof of use.
4. Measure whole-model parameters, GFLOPs and VRAM under identical tools; only the P5 added gate parameter count is derived here.
5. Conduct multi-seed paired experiments and true ablations (baseline / P5 gate) before claiming architectural causality or significant improvement.

## Artifact integrity independently checked on the laptop

- `SHA256_MANIFEST.csv`: **23/23 listed files present and matching recorded byte sizes and SHA-256 hashes** on 18 November 2026.
- The original results export archive hash matches `6c9a61b23ab502a4f744e6e25a8c1d76815e1d88f4bf47c7dff25c403eea58c2`.
- The additionally exported large E1 checkpoint matches frozen SHA-256 `ee0eb33a9af98d55a6095fc8fd1df63a197850129c053472707c16a63d25ddd8`.
- The additionally exported baseline checkpoint matches frozen SHA-256 `06ae19405c1d734e37cfa5fdc958fcd0bd0a78680fdb1a8c88669d9cec44638c`.
- OneDrive folder presence and local hashes are confirmed; **cloud synchronization completion is not independently established**.

**Preservation:** This audit is a new derived document. Do not alter original frozen manifests, test JSONs, CSVs or archived checkpoints when preparing a paper.
