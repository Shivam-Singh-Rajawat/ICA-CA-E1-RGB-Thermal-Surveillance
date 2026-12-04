# UPES HPC: PBS GPU isolation / physical GPU assignment request

Project: ICA-CA E2 (YOLO11 RGB-Thermal LLVIP)
User: <HPC_USER>
Date: 2026-11-30
Issue: PBS GPU jobs obtain `ngpus=1`, but all eight H100 GPUs are visible to CUDA on both gpu01 and gpu02.

Evidence:
- Job 49401.mgmt01: gpu01, PBS exec_vnode=(gpu01:ncpus=4:ngpus=1:mem=25165824kb), exit=1.
- Job 49402.mgmt01: gpu02, PBS exec_vnode=(gpu02:ncpus=4:ngpus=1:mem=25165824kb), exit=1.
- Both jobs: CUDA_VISIBLE_DEVICES=UNSET, NVIDIA_VISIBLE_DEVICES=UNSET, PBS_GPUFILE=UNSET.
- PyTorch 2.8.0+cu128 sees torch.cuda.device_count()==8, although ngpus=1 was requested.
- /proc/self/cgroup in prior GPU probe: 0::/system.slice/pbs.service.
- PBS node reports gpu01/gpu02 each ngpus=8, with shared placement.
- On each failing job, tests/preflight.py aborts before any GPU workload to avoid using unassigned/occupied devices.
- Repro logs: logs/preflight-49401.mgmt01.log and logs/preflight-49402.mgmt01.log.
- CPU validation succeeded: logs/realcpu-49408.mgmt01.log; fusion model forward/backward, real paired data, optimizer step and inference all pass.

Admin assistance requested:
1. Configure a PBS GPU assignment hook to map each job's ngpus=1 resource to an exclusive H100 UUID and export CUDA_VISIBLE_DEVICES for that job (or document the existing officially supported mapping).
2. Enforce GPU isolation at the device/container level or otherwise ensure two jobs cannot be assigned the same physical GPU.
3. Verify torch.cuda.device_count()==1 with one requested GPU and that no other user's active GPU is selected.
4. Confirm how users should launch single-GPU jobs on gpu01/gpu02.

Our side: jobs/preflight.pbs now performs a clearer single-device binding guard and exits with code 42 if no unique device binding exists. No training job will run until the assignment mechanism is confirmed.
