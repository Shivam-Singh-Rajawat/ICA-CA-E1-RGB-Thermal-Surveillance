"""Read-only paired LLVIP loader for ICA-CA E2 training/validation."""
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

class PairedLLVIP(Dataset):
    def __init__(self, root, split, size=640, flip_prob=0.0):
        self.root=Path(root)
        if split not in ("train","val"):
            raise ValueError("Training loader supports train/val only")
        if size<=0 or size%32 or not 0<=flip_prob<=1:
            raise ValueError("Invalid size or flip probability")
        if split=="val" and flip_prob:
            raise ValueError("Validation augmentation is disabled")
        self.split,self.size,self.flip_prob=split,size,flip_prob
        stage=self.root/"strict-v3"
        def read(mod):
            return [Path(s.strip()) for s in (stage/f"{split}_{mod}.txt").read_text().splitlines() if s.strip()]
        rgb,ir=read("rgb"),read("ir")
        if not rgb or len(rgb)!=len(ir) or any(a.name!=b.name for a,b in zip(rgb,ir)) or len({a.name for a in rgb})!=len(rgb):
            raise ValueError("Invalid or mismatched pair manifest")
        self.pairs=list(zip(rgb,ir))
        self.labels=self.root/"llvip-data"/"labels"/"train"

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self,i):
        r,t=self.pairs[i]
        with Image.open(r) as a, Image.open(t) as b:
            a,b=a.convert("RGB"),b.convert("RGB")
            if a.size!=b.size:
                raise ValueError(f"Pair dimensions differ: {r.name}")
            w,h=a.size
            s=self.size
            scale=min(s/w,s/h)
            nw,nh=round(w*scale),round(h*scale)
            left,top=(s-nw)//2,(s-nh)//2
            def pad(im):
                canvas=Image.new("RGB",(s,s),(114,114,114))
                canvas.paste(im.resize((nw,nh),Image.Resampling.BILINEAR),(left,top))
                return np.array(canvas)
            x=np.concatenate([pad(a),pad(b)],axis=2)
        rows=[list(map(float,l.split())) for l in (self.labels/(r.stem+".txt")).read_text().splitlines() if l.strip()]
        labels=np.asarray(rows,dtype=np.float32).reshape(-1,5)
        if not np.isfinite(labels).all() or np.any(labels[:,0]!=0) or np.any(labels[:,1:]<0) or np.any(labels[:,1:]>1) or np.any(labels[:,3:]<=0):
            raise ValueError(f"Invalid annotation: {r.name}")
        boxes=labels[:,1:].copy()
        boxes[:,0]=(boxes[:,0]*nw+left)/s
        boxes[:,1]=(boxes[:,1]*nh+top)/s
        boxes[:,2]*=nw/s
        boxes[:,3]*=nh/s
        if self.flip_prob and random.random()<self.flip_prob:
            x=x[:,::-1,:]
            boxes[:,0]=1-boxes[:,0]
        return {"img":torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).float()/255,
                "cls":torch.from_numpy(labels[:,:1].copy()),"bboxes":torch.from_numpy(boxes),
                "im_file":str(r),"ori_shape":(h,w),"ratio_pad":((nw/w,nh/h),(left,top))}

def collate_pairs(items):
    return {"img":torch.stack([a["img"] for a in items]),
            "cls":torch.cat([a["cls"] for a in items]),
            "bboxes":torch.cat([a["bboxes"] for a in items]),
            "batch_idx":torch.cat([torch.full((len(a["cls"]),),i,dtype=torch.long) for i,a in enumerate(items)]),
            **{k:[a[k] for a in items] for k in ("im_file","ori_shape","ratio_pad")}}
