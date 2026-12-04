import os
import torch
from e2_model import ICACAE2
torch.set_num_threads(4)
torch.manual_seed(42)
assert not torch.cuda.is_available(), "CPU-only isolation failed"
print("PyTorch", torch.__version__, flush=True)
model=ICACAE2(rca=True).cpu().train()
print("Parameters", sum(p.numel() for p in model.parameters()), flush=True)
x=torch.rand(1,6,320,320,requires_grad=True)
batch={"img":x,"batch_idx":torch.tensor([0]),"cls":torch.tensor([[0.0]]),"bboxes":torch.tensor([[0.5,0.5,0.2,0.4]])}
loss,items=model.loss(batch)
loss=loss.sum()
assert torch.isfinite(loss)
print("FORWARD AND LOSS PASS",loss.item(),flush=True)
loss.backward()
assert x.grad is not None and torch.isfinite(x.grad).all()
assert x.grad[:,:3].abs().sum()>0 and x.grad[:,3:].abs().sum()>0
print("RGB AND THERMAL GRADIENT PASS",flush=True)
gate=model.fusions["10"].channel_attention
g=gate.expand.weight.grad
assert g is not None and torch.isfinite(g).all() and g.abs().sum()>0
print("RCA GRADIENT PASS",flush=True)
print("CPU PREFLIGHT PASSED",flush=True)
