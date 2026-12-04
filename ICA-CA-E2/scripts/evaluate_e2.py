"""Read-only ICA-CA E2 validation selection and official LLVIP test evaluation."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile
from datetime import datetime, timezone
import numpy as np

ROOT = Path.home() / 'ICA-CA-E2'
DATA = Path.home() / 'ICA-CA-E1'
STAGE = DATA / 'strict-v3'
THRESHOLDS = np.linspace(.5,.95,10)
EPOCHS = (10,20,30,40,50,60)
COUNTS = {'train':10823,'val':1202,'test':3463}


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    with path.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)


def native_boxes(boxes, shape, ratio_pad):
    b=np.asarray(boxes,dtype=np.float64).copy()
    h,w=shape
    (gx,gy),(px,py)=ratio_pad
    b[:,[0,2]]=np.clip((b[:,[0,2]]-px)/gx,0,w)
    b[:,[1,3]]=np.clip((b[:,[1,3]]-py)/gy,0,h)
    return b


def match_predictions(pred, gt):
    # Mirror E1's confidence-ordered, best-IoU, one-target-only matching.
    correct=np.zeros((len(pred),10),dtype=bool)
    if not len(pred) or not len(gt): return correct
    wh=np.maximum(np.minimum(pred[:,None,2:],gt[None,:,2:])-np.maximum(pred[:,None,:2],gt[None,:,:2]),0)
    inter=wh.prod(axis=2)
    pa=np.maximum(pred[:,2:]-pred[:,:2],0).prod(axis=1)
    ga=np.maximum(gt[:,2:]-gt[:,:2],0).prod(axis=1)
    iou=inter/np.maximum(pa[:,None]+ga[None,:]-inter,1e-12)
    best=iou.argmax(axis=1); seen=set()
    for i,j in enumerate(best):
        if iou[i,j]>.5 and int(j) not in seen:
            seen.add(int(j)); correct[i]=iou[i,j]>THRESHOLDS
            if len(seen)==len(gt): break
    return correct


def select_best(rows):
    return max(rows,key=lambda r:(r['metrics']['mAP50_95'],r['metrics']['mAP50'],-r['epoch']))


def metric_function():
    # Import just the exact E1 metric functions, avoiding E1/E2 module collisions.
    path=STAGE/'code/utils/metrics.py'
    digest=sha(path)
    old=json.loads((STAGE/'frozen_selection_v1.json').read_text())
    if digest!=old['source_code_metrics_sha256']:
        raise RuntimeError('E1 metrics source changed since frozen protocol; inspect before comparison')
    tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('ap_per_class','compute_ap')]
    if len(nodes)!=2: raise RuntimeError('Unexpected E1 metric implementation')
    if not hasattr(np,'trapz'): np.trapz=np.trapezoid
    ns={'np':np,'Path':Path}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
    return ns['ap_per_class'],digest


def summarize(correct,scores,targets,ap_func):
    n=len(targets)
    if n==0: raise RuntimeError('No ground-truth objects found')
    if not len(scores) or not correct.any():
        return {'TP':0,'FP':0,'FN':n,'precision':0.,'recall':0.,'F1':0.,'mAP50':0.,'mAP50_95':0.,'operating_point_note':'No matched detections; zero-prediction operating point'}
    tp,fp,fn,p,r,ap,f1,classes=ap_func(correct,scores,np.zeros(len(scores)),targets,plot=False)
    if ap.shape!=(1,10) or list(classes)!=[0]: raise RuntimeError('Unexpected AP output')
    return {'TP':int(tp[0]),'FP':int(fp[0]),'FN':int(fn[0]),'precision':float(p[0]),'recall':float(r[0]),'F1':float(f1[0]),'mAP50':float(ap[0,0]),'mAP50_95':float(ap.mean()),'operating_point_note':'E1 interpolated maximum-F1 operating point at IoU 0.5'}


def read_pairs(rgb_file,ir_file,split):
    paths=lambda p:[Path(v.strip()).resolve(strict=True) for v in Path(p).read_text().splitlines() if v.strip()]
    rgb,ir=paths(rgb_file),paths(ir_file)
    if len(rgb)!=COUNTS[split] or len(ir)!=len(rgb): raise ValueError(f'{split} pair count mismatch')
    if [p.name for p in rgb]!=[p.name for p in ir] or len({p.stem for p in rgb})!=len(rgb): raise ValueError(f'{split} pair names mismatch')
    expected='test' if split=='test' else 'train'
    if any(expected not in p.parts or not p.is_file() for p in rgb+ir): raise ValueError(f'{split} manifest contains unexpected image path')
    return list(zip(rgb,ir))


def make_dataset(split):
    import yaml
    from e2_data import PairedLLVIP
    cfg=yaml.safe_load((STAGE/'llvip_strict_v2.yaml').read_text())
    pairs=read_pairs(cfg[split+'_rgb'],cfg[split+'_ir'],split)
    train=read_pairs(STAGE/'train_rgb.txt',STAGE/'train_ir.txt','train')
    val=read_pairs(STAGE/'val_rgb.txt',STAGE/'val_ir.txt','val')
    stems=lambda ps:{r.stem for r,t in ps}
    if stems(train)&stems(val): raise ValueError('Train/validation overlap')
    if split=='val':
        if pairs!=val: raise ValueError('E1 and E2 validation manifests differ')
        ds=PairedLLVIP(DATA,'val',size=640,flip_prob=0.)
    else:
        if stems(pairs)&(stems(train)|stems(val)): raise ValueError('Official test overlaps train/val stems')
        # The existing __getitem__ is split-independent; only initialization is extended.
        class TestLLVIP(PairedLLVIP):
            def __init__(self):
                self.root=DATA; self.split='test'; self.size=640; self.flip_prob=0.
                self.pairs=pairs; self.labels=DATA/'llvip-data/labels/test'
        ds=TestLLVIP()
    if not all((ds.labels/(r.stem+'.txt')).is_file() for r,_ in pairs): raise FileNotFoundError(f'Missing labels in {ds.labels}')
    if len(ds)!=COUNTS[split]: raise ValueError('Dataset count mismatch')
    return ds,{'rgb_manifest':str(cfg[split+'_rgb']),'ir_manifest':str(cfg[split+'_ir']),'rgb_sha256':sha(Path(cfg[split+'_rgb'])),'ir_sha256':sha(Path(cfg[split+'_ir']))}


def xywh_numpy(a):
    a=np.asarray(a,dtype=float); return np.concatenate((a[:,:2]-a[:,2:]/2,a[:,:2]+a[:,2:]/2),axis=1)


def evaluate(weights,epoch,ds,manifest,split,device,precision,ap_func,metrics_sha,limit=0):
    import torch
    from torchvision.ops import nms
    from torch.utils.data import DataLoader
    from e2_model import ICACAE2
    from e2_data import collate_pairs
    with zipfile.ZipFile(weights) as z:
        if z.testzip() is not None: raise RuntimeError(f'Corrupt checkpoint {weights}')
    digest=sha(weights)
    ckpt=torch.load(weights,map_location='cpu',weights_only=True)
    if int(ckpt['epoch'])+1!=epoch or ckpt['args']['no_rca'] is not False: raise ValueError('Wrong epoch or RCA setting')
    model=ICACAE2(rca=True)
    model.load_state_dict(ckpt['model'],strict=True); del ckpt
    if sum(p.numel() for p in model.parameters())!=65747863: raise RuntimeError('Unexpected parameter count')
    model=model.to(device).eval()
    if precision=='fp16': model.half()
    dtype=torch.float16 if precision=='fp16' else torch.float32
    def sync():
        if device.type=='cuda': torch.cuda.synchronize()
    def predict(img):
        output=model(img)
        decoded=output[0] if isinstance(output,(tuple,list)) else output
        if not isinstance(decoded,torch.Tensor) or decoded.ndim!=3 or decoded.shape[0]!=1 or decoded.shape[1]!=5:
            raise RuntimeError(f'Unexpected YOLO11 decoded output: {getattr(decoded,"shape",type(decoded))}')
        return decoded[0].T.float()
    loader=DataLoader(ds,batch_size=1,shuffle=False,num_workers=1,collate_fn=collate_pairs,pin_memory=device.type=='cuda')
    corrects=[]; scores=[]; targets=[]; inference=0.; post=0.; seen=0
    with torch.inference_mode():
        model(torch.zeros((1,6,640,640),device=device,dtype=dtype)); sync()
        for batch in loader:
            img=batch['img'].to(device=device,dtype=dtype,non_blocking=True)
            sync(); t=time.perf_counter(); decoded=predict(img); sync(); inference+=time.perf_counter()-t
            if not torch.isfinite(decoded).all(): raise RuntimeError('Nonfinite decoded detections; do not publish metrics')
            if (decoded[:,4]<0).any() or (decoded[:,4]>1).any(): raise RuntimeError('Unexpected score range')
            sync(); t=time.perf_counter()
            d=decoded[decoded[:,4]>.001]; d=d[d[:,4].argsort(descending=True)[:30000]]
            xyxy=torch.cat((d[:,:2]-d[:,2:4]/2,d[:,:2]+d[:,2:4]/2),dim=1)
            ids=nms(xyxy,d[:,4],.5)[:300]
            boxes=xyxy[ids]; conf=d[ids,4]
            sync(); post+=time.perf_counter()-t
            shape=batch['ori_shape'][0]; ratio=batch['ratio_pad'][0]
            pred=native_boxes(boxes.cpu().numpy(),shape,ratio)
            gt=native_boxes(xywh_numpy(batch['bboxes'].numpy()*640),shape,ratio)
            corrects.append(match_predictions(pred,gt)); scores.append(conf.cpu().numpy()); targets.append(batch['cls'].numpy().reshape(-1))
            seen+=1
            if seen%100==0 or seen==len(ds) or (limit and seen==limit): print(f'{split} epoch={epoch} images={seen}/{len(ds)}',flush=True)
            if limit and seen>=limit: break
    correct=np.concatenate(corrects); conf=np.concatenate(scores); target=np.concatenate(targets)
    if not limit and seen!=COUNTS[split]: raise RuntimeError('Incomplete evaluation')
    if split=='test' and not limit and len(target)!=8302: raise RuntimeError(f'Official test annotation count mismatch: {len(target)}')
    metrics=summarize(correct,conf,target,ap_func)
    del model
    if device.type=='cuda': torch.cuda.empty_cache()
    return {'split':split,'epoch':epoch,'weights':str(weights),'weights_sha256':digest,'images':seen,'ground_truth_boxes':len(target),'predictions_after_nms':len(conf),'metrics':metrics,'timing_ms_per_pair':{'inference':1000*inference/seen,'nms':1000*post/seen,'total':1000*(inference+post)/seen},'fps_inference_plus_nms':seen/(inference+post),'precision_mode':precision,'img_size':640,'batch_size':1,'conf_threshold':.001,'nms_iou':.5,'max_det':300,'e1_metrics_sha256':metrics_sha,'manifest':manifest,'smoke_only':bool(limit)}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',choices=['cuda','cpu'],default='cuda'); p.add_argument('--precision',choices=['fp16','fp32'],default='fp16'); p.add_argument('--out',type=Path,required=True); p.add_argument('--mode',choices=['smoke','full'],default='full'); a=p.parse_args()
    sys.path.insert(0,str(ROOT/'source'))
    import torch
    if a.device=='cpu' and a.precision!='fp32': p.error('CPU requires fp32')
    if a.device=='cuda':
        if not os.environ.get('PBS_JOBID'): raise RuntimeError('Use an allocated PBS job')
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        if torch.cuda.device_count()!=1 and os.environ.get('E2_SHARED_VISIBILITY_APPROVED')!='1': raise RuntimeError('No verified unique GPU; obtain site-approved assignment or use CPU')
        print('CUDA visibility',os.environ.get('CUDA_VISIBLE_DEVICES'),'count',torch.cuda.device_count(),flush=True)
    torch.set_num_threads(1); device=torch.device(a.device)
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    ap_func,metrics_sha=metric_function()
    val,manifest=make_dataset('val')
    weights=ROOT/'results/e2_rca'
    rows=[]
    for epoch in ((60,) if a.mode=='smoke' else EPOCHS):
        row=evaluate(weights/f'epoch_{epoch:03d}.pt',epoch,val,manifest,'val',device,a.precision,ap_func,metrics_sha,limit=8 if a.mode=='smoke' else 0)
        write_json(out/f'val_epoch_{epoch:03d}.json',row); rows.append(row); print(json.dumps(row),flush=True)
    if a.mode=='smoke': print('EVALUATION_SMOKE_PASSED',flush=True); return
    best=select_best(rows)
    record={'timestamp_utc':datetime.now(timezone.utc).isoformat(),'selection_metric':'validation mAP50_95; then mAP50; then earlier epoch','test_was_used_for_selection':False,'candidate_epochs':list(EPOCHS),'selected':best,'validation_results':rows,'evaluator_sha256':sha(Path(__file__)),'note':'E2 uses square PIL letterbox and raw weights; E1 preprocessing/EMA may differ. Prior project experiments have seen official test.'}
    write_json(out/'frozen_e2_selection.json',record)
    print('FROZEN_E2_SELECTION',best['epoch'],flush=True)
    # No official test dataset access before durable selection record exists.
    path=Path(best['weights'])
    if sha(path)!=best['weights_sha256']: raise RuntimeError('Selected checkpoint changed')
    test,manifest=make_dataset('test')
    result=evaluate(path,best['epoch'],test,manifest,'test',device,a.precision,ap_func,metrics_sha)
    if result['weights_sha256']!=best['weights_sha256']: raise RuntimeError('Test checkpoint hash mismatch')
    write_json(out/'official_test.json',result)
    print(json.dumps(result,indent=2),flush=True); print('E2_OFFICIAL_TEST_COMPLETE',flush=True)

if __name__=='__main__': main()
