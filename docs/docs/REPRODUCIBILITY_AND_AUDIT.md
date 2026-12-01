# Reproducibility and Evidence Audit — ICA-CA Strict-v3

**Audit date:** 18 November 2026, Asia/Kolkata.
**Status:** File export from the HPC to the local OneDrive project folder was checksum-verified and the extracted experiment records passed consistency checks.

## Cluster jobs

| Job | Role | Verified PBS result |
|---|---|---|
| 47168.mgmt01 | ICA-CA E1 training | Finished, exit 0; 60/60 epochs |
| 47222.mgmt01 | Matched ICAFusion baseline training | Finished, exit 0; 60/60 epochs |
| 47223.mgmt01 | Frozen-checkpoint official evaluation | Finished, exit 0; both models evaluated |
| 47253.mgmt01 | CPU report generation | Finished, exit 0; reports present |

Older held jobs 47173.mgmt01 and 47174.mgmt01 are not part of the final experiment and must not be released without a deliberate new experiment.

## Split and model-selection evidence

- Train: 10,823 RGB–thermal paired images.
- Internal validation: 1,202 paired images.
- Official LLVIP test: 3,463 paired images.
- Training: 60 epochs for both runs, batch 8, input 640.
- Selection: maximum internal-validation mAP50–95, E1 epoch 30 and ICAFusion epoch 41.
- Evaluation: same strict_v3_evaluate.py wrapper, batch 1, input 640, confidence threshold 0.001, IoU threshold 0.5, half precision enabled.
- Test evaluation only permitted after frozen checkpoint manifest and verified completion gates.

## Cryptographic record

**Transferred evidence archive:** strict_v3_results_export_20261118.tar.gz

**HPC archive SHA-256 / local archive SHA-256 (exact match):**
6c9a61b23ab502a4f744e6e25a8c1d76815e1d88f4bf47c7dff25c403eea58c2

**Frozen selected checkpoints (stored on HPC, not copied into this small evidence archive):**

- ICA-CA E1 best.pt: ee0eb33a9af98d55a6095fc8fd1df63a197850129c053472707c16a63d25ddd8
- ICAFusion baseline best.pt: 06ae19405c1d734e37cfa5fdc958fcd0bd0a78680fdb1a8c88669d9cec44638c

**Training CSV hashes (verified against exported files):**

- E1 results.csv: 79720dac53a56e944831b150c8b54e7555668909ea3a901ed8df54a9ab398149
- Baseline results.csv: 98a18bfc79aaff4deb869281e15e0f36f5997348d8cc288f74d10a7eb9e11ac8

The extracted audit checked that:
1. Both test summaries contain exactly 3,463 image pairs.
2. Each summary references the checkpoint SHA-256 recorded in the frozen selection manifest.
3. Both training CSVs contain exactly 60 epoch rows.
4. Both training CSV file digests match the manifest.
5. All four expected PNG plots are nonempty.
6. The exported archive SHA-256 is identical on the HPC and laptop.

## Re-run the local evidence check

In PowerShell, change to this folder and run:

    (Get-FileHash .\strict_v3_results_export_20261118.tar.gz -Algorithm SHA256).Hash
    (Import-Csv .\training_runs\E1_CA_STRICT\results.csv).Count
    (Import-Csv .\training_runs\ICAFUS_BASE_STRICT_B8\results.csv).Count
    Get-ChildItem .\analysis_reports\strict_v3_b8\

The checksum should match the above SHA-256; both row counts should be 60.

## What the archive does NOT include

- Raw LLVIP image data or labels.
- Large model checkpoint binaries; their SHA-256 hashes and HPC paths are recorded in the manifest.
- Full source repository history or environment lockfile.
- Per-image prediction data, bootstrap confidence intervals, multi-seed evaluations or new ablations.

The archived evaluation wrapper and freeze script document the evaluation gates, but the full source code and pretrained weights still reside on the university HPC. Reproduction on another machine requires that source, environment, checkpoint files, and permitted LLVIP dataset access.

## Integrity and publication caveats

Strict-v3 checkpoint selection did not consult official-test metrics. However, earlier experiments in the overall project had evaluated the LLVIP official test. Neither the results nor this archive establishes that the official test is globally unseen to the entire research project.

The upstream miss-rate fields were hard-coded to zero. These fields are excluded from the comparison; report them as **not available**, not 0%.

This audit verifies artifact consistency and traceability, not independent replication or statistical significance.
