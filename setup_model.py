from pathlib import Path
import importlib,sys,hashlib
root=Path(__file__).resolve().parent
files=["train.py","test.py","models/common.py","models/experimental.py",
       "models/transformer/ica_ca_e1.yaml","evaluation/comparison.csv",
       "checkpoints/ICA_CA_E1_best.pt","checkpoints/ICAFusion_baseline_best.pt"]
success=True
for rel in files:
 ok=(root/rel).is_file()
 print("PASS" if ok else "MISSING",rel);success &= ok
for name in ["torch","cv2","numpy","scipy","yaml","timm","einops","thop"]:
 try:
  pkg=importlib.import_module(name);print("OK",name,getattr(pkg,"__version__",""))
 except Exception as err:
  print("NOT INSTALLED",name,err);success=False
print("This checks files/imports, not live inference")
sys.exit(0 if success else 1)
