from pathlib import Path
import importlib.util
assert importlib.util.find_spec("e2_data") is not None, "Paired loader not implemented"
import tempfile
import numpy as np
import torch
from PIL import Image
from e2_data import PairedLLVIP, collate_pairs
with tempfile.TemporaryDirectory() as d:
    r=Path(d)
    s=r/"strict-v3"; s.mkdir()
    for mod in ("visible","infrared"):
        p=r/"llvip-data"/mod/"train"; p.mkdir(parents=True)
        a=np.zeros((40,80,3),dtype=np.uint8)
        a[10:30,10:30]=[255,0,0] if mod=="visible" else [0,255,0]
        Image.fromarray(a).save(p/"a.png")
        (s/("train_"+("rgb" if mod=="visible" else "ir")+".txt")).write_text(str(p/"a.png")+"\n")
    p=r/"llvip-data"/"labels"/"train"; p.mkdir(parents=True)
    (p/"a.txt").write_text("0 0.25 0.5 0.25 0.5\n")
    ds=PairedLLVIP(r,"train",64,flip_prob=0)
    a=ds[0]
    assert a["img"].shape==(6,64,64) and a["img"].dtype==torch.float32
    assert torch.allclose(a["bboxes"],torch.tensor([[.25,.5,.25,.25]]))
    assert a["img"][0,32,16]==1 and a["img"][4,32,16]==1
    assert a["img"][1,32,16]==0 and a["img"][3,32,16]==0
    b=PairedLLVIP(r,"train",64,flip_prob=1)[0]
    assert torch.equal(b["img"],a["img"].flip(-1))
    assert torch.allclose(b["bboxes"],torch.tensor([[.75,.5,.25,.25]]))
    batch=collate_pairs([a,b])
    assert batch["img"].shape==(2,6,64,64)
    assert batch["batch_idx"].tolist()==[0,1]
    (s/"train_ir.txt").write_text(str(r/"wrong.png")+"\n")
    try: PairedLLVIP(r,"train",64)
    except ValueError: pass
    else: raise AssertionError("Mismatched pair accepted")
root=Path.home()/"ICA-CA-E1"
for split,n in [("train",10823),("val",1202)]:
    ds=PairedLLVIP(root,split,640)
    assert len(ds)==n
    item=ds[0]
    assert item["img"].shape==(6,640,640)
    assert item["bboxes"].shape[1]==4 and torch.isfinite(item["bboxes"]).all()
    print(split,len(ds),"real pair verified",flush=True)
print("PAIRED LOADER PASS")
