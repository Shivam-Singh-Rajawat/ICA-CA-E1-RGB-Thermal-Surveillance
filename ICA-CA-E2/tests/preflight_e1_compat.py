import os
import torch
from e2_model import ICACAE2

print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA_VISIBLE_DEVICES:",
      os.getenv("CUDA_VISIBLE_DEVICES"))
print("Visible GPUs:", torch.cuda.device_count())

assert torch.cuda.is_available(), "CUDA unavailable"

# Do not assume GPU 0 belongs to our job.
assert torch.cuda.is_available(), "CUDA unavailable"
if torch.cuda.device_count() > 1:
    import os
    if os.environ.get("E2_SHARED_VISIBILITY_APPROVED") != "1":
        raise RuntimeError("Shared GPU visibility requires HPC approval")
    print("WARNING: E1-compatible shared GPU visibility", flush=True)

device = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(device))
print("Capability:", torch.cuda.get_device_capability(device))

model = ICACAE2(rca=True).to(device)

params = sum(p.numel() for p in model.parameters())
print("Model parameters:", params)

model.train()

x = torch.rand(
    1, 6, 640, 640,
    device=device,
    requires_grad=True
)

batch = {
    "img": x,
    "batch_idx": torch.tensor([0], device=device),
    "cls": torch.tensor([[0.0]], device=device),
    "bboxes": torch.tensor(
        [[0.5, 0.5, 0.2, 0.4]],
        device=device
    )
}

loss, items = model.loss(batch)
loss = loss.sum()

assert torch.isfinite(loss)
print("FORWARD AND LOSS: PASS", loss.item())

loss.backward()

assert x.grad is not None
assert torch.isfinite(x.grad).all()
assert x.grad[:, :3].abs().sum() > 0
assert x.grad[:, 3:].abs().sum() > 0

print("BACKWARD RGB + THERMAL: PASS")

gate = model.fusions["10"].channel_attention
assert gate.expand.weight.grad is not None

print("RCA GRADIENT: PASS")

torch.cuda.synchronize()

print(
    "Peak allocated GPU memory GiB:",
    torch.cuda.max_memory_allocated() / 2**30
)

print("E2 TRAINING-PATH PREFLIGHT PASSED")
