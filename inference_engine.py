#!/usr/bin/env python3
"""ICA-CA E1 college demonstration: paired RGB + thermal pedestrian detection.

This code uses the actual frozen strict-v3 dual-stream model. One-sensor
pseudo modes are UI demonstrations only, NOT scientifically valid thermal
fusion inference. Inputs must be aligned for meaningful bounding boxes.

The script lives alongside the extracted `code/` directory and points at the
existing, untouched best.pt checkpoint in ../strict-v3-final-results.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

# The original research checkpoint contains Python model objects. Load only
# the checkpoint saved by YOUR project. Never use untrusted .pt files.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_DEFAULT = ROOT
WEIGHTS_DEFAULT = ROOT / "checkpoints" / "ICA_CA_E1_best.pt"
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_TYPES = {".mp4", ".avi", ".mkv", ".mov", ".m4v", ".wmv", ".mpg", ".mpeg"}
SHA256_EXPECTED = "ee0eb33a9af98d55a6095fc8fd1df63a197850129c053472707c16a63d25ddd8"


def arguments():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="ICA-CA E1 paired RGB + thermal pedestrian detection demo",
    )
    p.add_argument("--rgb", help="RGB image, folder, video, RTSP URL, or camera index (0,1,...)")
    p.add_argument("--thermal", help="Thermal image, folder, video, RTSP URL, or camera index")
    p.add_argument("--pseudo-thermal", action="store_true",
                   help="Use grayscale RGB in place of thermal (DEMO ONLY; NOT REAL FUSION)")
    p.add_argument("--pseudo-rgb", action="store_true",
                   help="Use thermal in place of RGB (DEMO ONLY; NOT VALIDATED)")
    p.add_argument("--resize-thermal", action="store_true",
                   help="Resize thermal to RGB dimensions; cameras must be calibrated/aligned first")
    p.add_argument("--weights", type=Path, default=WEIGHTS_DEFAULT,
                   help="Trusted ICA-CA E1 checkpoint from the strict-v3 run")
    p.add_argument("--repo", type=Path, default=REPO_DEFAULT,
                   help="Original ICAFusion / ICA-CA source directory containing models/ and utils/")
    p.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    p.add_argument("--img-size", type=int, default=640, help="Letterbox input size, multiple of 32")
    p.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    p.add_argument("--save", action="store_true", help="Save annotated video or webcam capture")
    p.add_argument("--no-display", action="store_true", help="Do not open an OpenCV display window")
    p.add_argument("--max-frames", type=int, default=0, help="0 means unlimited")
    p.add_argument("--output", type=Path, default=ROOT / "outputs", help="Save directory")
    p.add_argument("--display-width", type=int, default=640, help="Width of each visual panel")
    args = p.parse_args()

    if args.pseudo_thermal and args.pseudo_rgb:
        p.error("Choose at most one pseudo modality")
    if args.pseudo_thermal:
        if not args.rgb or args.thermal:
            p.error("--pseudo-thermal requires only --rgb")
    elif args.pseudo_rgb:
        if not args.thermal or args.rgb:
            p.error("--pseudo-rgb requires only --thermal")
    elif not (args.rgb and args.thermal):
        p.error("Real ICA-CA E1 inference needs --rgb AND --thermal; use a pseudo flag for a demo only")
    if not (0 < args.conf <= 1 and 0 < args.iou <= 1):
        p.error("--conf and --iou must be between 0 and 1")
    if args.img_size < 64 or args.img_size % 32:
        p.error("--img-size must be at least 64 and divisible by 32")
    if args.display_width < 160:
        p.error("--display-width must be at least 160")
    if args.max_frames < 0:
        p.error("--max-frames cannot be negative")
    return args


def kind(source):
    if source is None:
        return None
    if re.fullmatch(r"\d+", source):
        return "camera"
    if source.startswith(("rtsp://", "http://", "https://")):
        return "video"
    p = Path(source)
    if p.is_dir():
        return "folder"
    if not p.is_file():
        raise FileNotFoundError(f"Input does not exist: {source}")
    if p.suffix.lower() in IMAGE_TYPES:
        return "image"
    if p.suffix.lower() in VIDEO_TYPES:
        return "video"
    raise ValueError(f"Unsupported input: {source}")


def image_pairs(args):
    rgb_kind = kind(args.rgb)
    ir_kind = kind(args.thermal)
    active_kind = rgb_kind or ir_kind
    if rgb_kind and ir_kind and rgb_kind != ir_kind:
        raise ValueError("The RGB and thermal sources must both be images, folders, videos or cameras")
    if active_kind == "image":
        yield args.rgb, args.thermal, "image"
    elif active_kind == "folder":
        def index_by_stem(folder):
            if folder is None:
                return None
            files = sorted(x for x in Path(folder).iterdir() if x.is_file() and x.suffix.lower() in IMAGE_TYPES)
            result = {}
            for x in files:
                if x.stem in result:
                    raise ValueError(f"Duplicate image stem in {folder}: {x.stem}")
                result[x.stem] = str(x)
            return result
        rgb_files, ir_files = index_by_stem(args.rgb), index_by_stem(args.thermal)
        keys = sorted((set(rgb_files) if rgb_files is not None else set(ir_files or {}))
                      & (set(ir_files) if ir_files is not None else set(rgb_files or {})))
        if not keys:
            raise ValueError("No matched image stems between RGB and thermal folders")
        print(f"Matched {len(keys)} image pair(s) by filename stem")
        for stem in keys:
            yield rgb_files[stem] if rgb_files is not None else None, ir_files[stem] if ir_files is not None else None, stem
    else:
        raise ValueError(f"Expected an image or directory, got {active_kind}")


def bgr8(frame, thermal=False):
    if frame is None:
        raise ValueError("Camera/image returned no pixels")
    if frame.dtype != np.uint8:
        if thermal:
            warnings.warn("Converting high-bit-depth thermal data to 8-bit per frame; this is NOT temperature measurement", stacklevel=2)
        arr = frame.astype(np.float32)
        lo = float(np.nanmin(arr))
        hi = float(np.nanmax(arr))
        frame = np.clip((arr - lo) * (255.0 / max(hi - lo, 1.0)), 0, 255).astype(np.uint8)
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim != 3:
        raise ValueError(f"Unsupported pixel array shape: {frame.shape}")
    if frame.shape[2] == 1:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    if frame.shape[2] == 3:
        return frame
    raise ValueError(f"Unsupported number of channels: {frame.shape}")


def ensure_pair(rgb, thermal, args):
    if rgb is None:
        thermal = bgr8(thermal, thermal=True)
        rgb = cv2.cvtColor(cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    elif thermal is None:
        rgb = bgr8(rgb)
        thermal = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    else:
        rgb = bgr8(rgb)
        thermal = bgr8(thermal, thermal=True)
    if rgb.shape[:2] != thermal.shape[:2]:
        if not args.resize_thermal:
            raise ValueError("RGB and thermal must be spatially aligned and equal-size. Use --resize-thermal ONLY if calibrated")
        thermal = cv2.resize(thermal, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    return rgb, thermal


def load_detector(args):
    if not args.weights.is_file():
        raise FileNotFoundError(f"Missing saved checkpoint: {args.weights}")
    if not (args.repo / "models" / "experimental.py").exists():
        raise FileNotFoundError(f"Missing original source code: {args.repo}")
    sys.path.insert(0, str(args.repo.resolve()))
    try:
        import torch
        from models.experimental import attempt_load
        from utils.datasets import letterbox
        from utils.general import non_max_suppression, scale_coords
    except ImportError as exc:
        raise RuntimeError("Missing dependencies; create the Python 3.11 environment and install requirements") from exc
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this laptop; use --device cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))
        print("NOTICE: CPU inference on a 120M-parameter model may be slow; still images are recommended")
    print("Loading trusted saved ICA-CA E1 weights:", args.weights)
    # The source's attempt_load unpickles the saved model. Do NOT pass third-party checkpoints.
    model = attempt_load(str(args.weights), map_location=device)
    model.eval()
    half = device.type == "cuda"
    model.half() if half else model.float()
    if getattr(model, "yaml", {}).get("nc", 1) != 1:
        warnings.warn("Expected a 1-class person detector; check the loaded checkpoint", stacklevel=2)
    print("Model loaded on", device, "| FP16", half)
    return torch, model, letterbox, non_max_suppression, scale_coords, device, half


def infer(rgb, thermal, args, runtime):
    torch, model, letterbox, nms, scale_coords, device, half = runtime
    h0, w0 = rgb.shape[:2]
    ratio = args.img_size / max(h0, w0)
    wh = (max(1, int(w0 * ratio)), max(1, int(h0 * ratio)))
    interp = cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
    if (w0, h0) != wh:
        rgb_scaled = cv2.resize(rgb, wh, interpolation=interp)
        thermal_scaled = cv2.resize(thermal, wh, interpolation=interp)
    else:
        rgb_scaled, thermal_scaled = rgb, thermal
    rgb_input, _, _ = letterbox(rgb_scaled, args.img_size, auto=False, scaleup=False)
    ir_input, _, _ = letterbox(thermal_scaled, args.img_size, auto=False, scaleup=False)
    def tensor(img):
        x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))
        t = torch.from_numpy(x).unsqueeze(0).to(device)
        return t.half().div_(255.0) if half else t.float().div_(255.0)
    with torch.inference_mode():
        # Actual original 2-input model, not a standard RGB-only YOLO checkpoint.
        prediction = model(tensor(rgb_input), tensor(ir_input), augment=False)
        if isinstance(prediction, (tuple, list)):
            prediction = prediction[0]
        detections = nms(prediction, args.conf, args.iou, classes=[0], multi_label=True)[0]
        if len(detections):
            detections[:, :4] = scale_coords(rgb_input.shape[:2], detections[:, :4], rgb.shape[:2]).round()
    return detections.detach().cpu().numpy() if len(detections) else np.zeros((0, 6), dtype=float)


def draw(rgb, thermal, boxes, args, elapsed, demo_mode):
    width = args.display_width
    height = max(1, round(rgb.shape[0] * width / rgb.shape[1]))
    width = max(160, width)
    left = cv2.resize(rgb.copy(), (width, height))
    right = cv2.resize(thermal.copy(), (width, height))
    sx = width / rgb.shape[1]
    sy = height / rgb.shape[0]
    for x1, y1, x2, y2, confidence, _cls in boxes:
        a, b, c, d = int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy)
        for panel in (left, right):
            cv2.rectangle(panel, (a, b), (c, d), (40, 226, 110), 2)
            cv2.rectangle(panel, (a, max(0, b-25)), (min(width-1, a+205), b), (40, 226, 110), -1)
            cv2.putText(panel, f"PERSON {confidence:.2f}", (a+3, max(13, b-7)),
                        cv2.FONT_HERSHEY_SIMPLEX, .50, (8, 34, 16), 1, cv2.LINE_AA)
    top = np.zeros((44, width*2, 3), dtype=np.uint8)
    cv2.putText(top, "ICA-CA E1  |  RGB + THERMAL PEDESTRIAN DETECTOR", (13, 29),
                cv2.FONT_HERSHEY_SIMPLEX, .64, (220, 235, 245), 2, cv2.LINE_AA)
    cv2.putText(left, "SIMULATED RGB" if args.pseudo_rgb else "RGB", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(right, "THERMAL" if not args.pseudo_thermal else "SIMULATED THERMAL", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, .73, (255, 255, 255), 2, cv2.LINE_AA)
    caption = "DEMO ONLY - SIMULATED SENSOR" if demo_mode else "PAIRED RGB + THERMAL INPUT"
    bottom = np.zeros((45, width*2, 3), dtype=np.uint8)
    cv2.putText(bottom, f"People: {len(boxes)}  |  Inference+NMS: {elapsed*1000:.0f} ms  |  {caption}  |  Q=quit  S=snapshot",
                (13, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (220, 235, 245), 1, cv2.LINE_AA)
    return np.vstack((top, np.hstack((left, right)), bottom))


def open_capture(source):
    if source is None:
        return None
    src = int(source) if re.fullmatch(r"\d+", source) else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise OSError(f"Unable to open video or camera: {source}")
    return cap


def main():
    args = arguments()
    demo_mode = args.pseudo_thermal or args.pseudo_rgb
    if demo_mode:
        print("\nWARNING: SIMULATED MODALITY - results are NOT validated RGB-thermal fusion results.\n")
    else:
        print("REAL FUSION MODE: camera feeds must be aligned and synchronized as closely as possible")
    mode = kind(args.rgb or args.thermal)
    if args.rgb and args.thermal and kind(args.rgb) != kind(args.thermal):
        raise ValueError("Both modalities must use the same source type")
    if mode == "camera":
        print("Live USB-camera frames are sequential, NOT hardware synchronized; use calibrated paired sensors")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    runtime = load_detector(args)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    processed = 0
    writer = None
    rgb_cap = ir_cap = None
    try:
        if mode in ("image", "folder"):
            for rgb_file, thermal_file, name in image_pairs(args):
                rgb = cv2.imread(str(rgb_file), cv2.IMREAD_COLOR) if rgb_file else None
                thermal = cv2.imread(str(thermal_file), cv2.IMREAD_UNCHANGED) if thermal_file else None
                rgb, thermal = ensure_pair(rgb, thermal, args)
                start = time.perf_counter()
                boxes = infer(rgb, thermal, args, runtime)
                panel = draw(rgb, thermal, boxes, args, time.perf_counter()-start, demo_mode)
                destination = out / f"ICA_CA_E1_{Path(name).stem}_{stamp}.jpg"
                if not cv2.imwrite(str(destination), panel):
                    raise OSError(f"Could not write image: {destination}")
                processed += 1
                print(f"[{processed}] {name}: {len(boxes)} person(s), saved {destination}")
                if not args.no_display:
                    cv2.imshow("ICA-CA E1 | College Demo", panel)
                    key = cv2.waitKey(0) & 0xFF
                    if key in (ord('q'), 27):
                        break
                if args.max_frames and processed >= args.max_frames:
                    break
        else:
            rgb_cap = open_capture(args.rgb)
            ir_cap = open_capture(args.thermal)
            fps_cap = (rgb_cap or ir_cap).get(cv2.CAP_PROP_FPS)
            fps_out = fps_cap if 1 <= fps_cap <= 120 else 10
            print(f"Reading {mode}. Press Q in the video window to quit; S to save screenshot.")
            while True:
                ok_rgb, rgb = rgb_cap.read() if rgb_cap else (True, None)
                ok_ir, thermal = ir_cap.read() if ir_cap else (True, None)
                if not ok_rgb or not ok_ir:
                    print("Source ended or camera frame unavailable")
                    break
                rgb, thermal = ensure_pair(rgb, thermal, args)
                start = time.perf_counter()
                boxes = infer(rgb, thermal, args, runtime)
                panel = draw(rgb, thermal, boxes, args, time.perf_counter()-start, demo_mode)
                processed += 1
                if args.save:
                    if writer is None:
                        output_file = out / f"ICA_CA_E1_{stamp}.mp4"
                        h, w = panel.shape[:2]
                        writer = cv2.VideoWriter(str(output_file), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))
                        if not writer.isOpened():
                            raise OSError(f"Could not open video writer: {output_file}")
                        print("Recording to:", output_file)
                    writer.write(panel)
                print(f"Frame {processed}: persons={len(boxes)} time={time.perf_counter()-start:.2f}s", flush=True)
                if not args.no_display:
                    cv2.imshow("ICA-CA E1 | College Demo", panel)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord('q'), 27):
                        break
                    if key == ord('s'):
                        snap = out / f"snapshot_{stamp}_{processed:05}.jpg"
                        cv2.imwrite(str(snap), panel)
                        print("Saved screenshot:", snap)
                if args.max_frames and processed >= args.max_frames:
                    break
    finally:
        if rgb_cap is not None:
            rgb_cap.release()
        if ir_cap is not None:
            ir_cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
    print(f"Done. Processed {processed} frame(s). Output directory: {out}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv += ["--rgb", "0", "--pseudo-thermal"]
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped by user")
    except (ValueError, FileNotFoundError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
