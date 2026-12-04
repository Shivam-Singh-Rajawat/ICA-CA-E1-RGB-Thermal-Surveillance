"""ICA-CA strict-v3 evaluation. Supports VAL always; TEST only after freeze gate.

Uses the upstream test() function directly to avoid its hard-coded CLI test labels.
Preserves LLVIP official test until training and checkpoint selection are frozen.
"""
import argparse
import hashlib
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

HPC_ROOT=Path("/home/shivam.15279/ICA-CA-E1")
STAGE=HPC_ROOT/"strict-v3"
SOURCE=STAGE/"code"
DATA=STAGE/"llvip_strict_v2.yaml"
COUNTS={"val":1202,"test":3463}

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--split",choices=["val","test"],required=True)
    parser.add_argument("--freeze-record",type=Path,help="required for final test; freezes pretrained weights and protocol")
    parser.add_argument("--device",default="0")
    parser.add_argument("--batch-size",type=int,default=1)
    parser.add_argument("--img-size",type=int,default=640)
    args=parser.parse_args()
    if args.batch_size<1: parser.error("batch size must be >=1")
    if args.split=="test" and args.freeze_record is None:
        parser.error("final test requires the frozen-checkpoint selection record")
    for required in (SOURCE/"test.py",DATA):
        if not required.is_file():raise FileNotFoundError(required)
    weights=args.weights.resolve(strict=True)
    if STAGE/"training_runs" not in weights.parents or weights.name!="best.pt":
        raise ValueError("Only strict-v3 selected best.pt checkpoints are allowed")
    if not zipfile.is_zipfile(weights): raise ValueError("Weights aren't complete PyTorch ZIP archive")
    with zipfile.ZipFile(weights) as z:
        bad=z.testzip()
        if bad:raise ValueError(f"Checkpoint ZIP CRC bad: {bad}")
    sha=digest(weights)
    import yaml
    with DATA.open(encoding="utf-8") as f:data=yaml.safe_load(f)
    if args.split=="test":
        freeze=args.freeze_record.expanduser().resolve(strict=True)
        approved=json.loads(freeze.read_text(encoding="utf-8"))
        allowed=approved.get("selected_checkpoints",{})
        if str(weights) not in allowed:raise ValueError("Checkpoint not in frozen pretest selection")
        if allowed[str(weights)]!=sha:raise ValueError("Checkpoint SHA changed after selection")
        if approved.get("test_was_used_for_selection") is not False:
            raise ValueError("Freeze record cannot confirm test-free selection")
        if approved.get("both_training_jobs_verified_complete") is not True:
            raise ValueError("Both training jobs must be verified before test")
    rgb=data[f"{args.split}_rgb"]
    ir=data[f"{args.split}_ir"]
    rgb_list=Path(rgb).resolve(strict=True)
    ir_list=Path(ir).resolve(strict=True)
    paths_rgb=[Path(line) for line in rgb_list.read_text().splitlines() if line.strip()]
    paths_ir=[Path(line) for line in ir_list.read_text().splitlines() if line.strip()]
    n=COUNTS[args.split]
    if len(paths_rgb)!=n or len(paths_ir)!=n:
        raise ValueError("Incorrect paired split lengths")
    if [p.name for p in paths_rgb]!=[p.name for p in paths_ir]:
        raise ValueError("RGB and infrared paths are not paired by filename")
    if args.split=="val" and any("/test/" in str(p) for p in paths_rgb+paths_ir):
        raise ValueError("Validation accidentally includes official test images")
    for p in paths_rgb+paths_ir:
        if not p.is_file():raise FileNotFoundError(p)
    data["val_rgb"]=str(rgb_list)
    data["val_ir"]=str(ir_list)
    import torch
    if args.device!="cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use allocated PBS job")
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    run_name=f"{args.split}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{int(time.time_ns()%1000000)}"
    run_dir=output/run_name
    run_dir.mkdir(exist_ok=False)
    sys.path.insert(0,str(SOURCE))
    import test as evaluator
    opt=SimpleNamespace(device=args.device,project=str(output),name=run_name,
                        exist_ok=True,task="val",single_cls=False)
    values,_,_,timing=evaluator.test(
        data=data,weights=[str(weights)],batch_size=args.batch_size,
        imgsz=args.img_size,conf_thres=0.001,iou_thres=0.5,
        save_txt=False,save_json=False,plots=False,save_hybrid=False,
        save_conf=False,half_precision=True,opt=opt,labels_list=[])
    metric_names=("TP","FP","FN","F1","precision","recall","mAP50","mAP50_95")
    metrics={k:float(v) for k,v in zip(metric_names,values)}
    summary={"protocol":"strict-v3 frozen-checkpoint evaluation",
             "split":args.split,"image_pairs":n,
             "weights":str(weights),"weights_sha256":sha,
             "split_yaml":str(DATA),"rgb_manifest":str(rgb_list),
             "ir_manifest":str(ir_list),
             "batch_size":args.batch_size,"img_size":args.img_size,
             "device":args.device,"metrics":metrics,
             "timing_ms_per_image_inference_nms_total":[float(v) for v in timing[:3]],
             "validation_losses":"Not measured",
             "miss_rate_metrics":"Not available; upstream hard-codes MR to zero",
             "official_test_used_to_select_this_checkpoint":False,
             "research_caveat":("Earlier project experiments evaluated LLVIP official test. "
                  "This checkpoint was selected with strict-v3 internal validation only; "
                  "the official test is held out relative to this retraining, but "
                  "was not completely unseen by the research project.")}
    out=run_dir/"strict_v3_eval_summary.json"
    with out.open("x",encoding="utf-8") as f:json.dump(summary,f,indent=2)
    print("STRICT_V3_EVAL_REPORT",out,flush=True)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":
    main()
