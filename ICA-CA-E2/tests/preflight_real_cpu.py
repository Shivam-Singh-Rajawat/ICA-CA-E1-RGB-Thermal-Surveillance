from pathlib import Path
import gc
import torch
from e2_model import ICACAE2
from e2_data import PairedLLVIP,collate_pairs
torch.set_num_threads(4)
assert not torch.cuda.is_available()
root=Path.home()/"ICA-CA-E1"
train=PairedLLVIP(root,"train",640)
val=PairedLLVIP(root,"val",640)
batch=collate_pairs([train[0]])
v=collate_pairs([val[0]])
for rca in (True,False):
    torch.manual_seed(42)
    model=ICACAE2(rca=rca).train()
    opt=torch.optim.SGD(model.parameters(),lr=0.0001)
    print("VARIANT",rca,"PARAMS",sum(p.numel() for p in model.parameters()),flush=True)
    x=batch["img"].clone().requires_grad_(True)
    loss,_=model.loss({**batch,"img":x})
    loss=loss.sum()
    assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad[:,:3].abs().sum()>0 and x.grad[:,3:].abs().sum()>0
    if rca:
        g=model.fusions["10"].channel_attention.expand.weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum()>0
    param=next(model.thermal_backbone.parameters())
    before=param.detach().clone()
    opt.step()
    assert torch.isfinite(param).all() and not torch.equal(before,param)
    print("REAL PAIR OPTIMIZER STEP PASS",loss.item(),flush=True)
    model.eval()
    with torch.no_grad():
        pred=model(v["img"])
        decoded=pred[0] if isinstance(pred,tuple) else pred
        assert isinstance(decoded,torch.Tensor) and decoded.shape==(1,5,8400) and torch.isfinite(decoded).all()
    print("VALIDATION INFERENCE PASS",tuple(decoded.shape),flush=True)
    del opt,model,loss,x,pred,decoded,param,before
    gc.collect()
print("REAL DATA BOTH VARIANTS PASS",flush=True)
