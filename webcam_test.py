"""ICA-CA E1 webcam demo: ONE visible RGB view with person detections.

The trained model has TWO input streams. A single ordinary RGB webcam supplies
the live image; grayscale RGB is passed as pseudo-thermal internally.
That is a UI demo, NOT a true infrared sensor or validated fusion accuracy.
"""
import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import cv2

from inference_engine import ensure_pair, infer, load_detector

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "checkpoints" / "ICA_CA_E1_best.pt"
OUTPUTS = ROOT / "outputs"


def annotate_rgb(frame, boxes, elapsed):
    """Draw detections on the RGB frame only (never create a second panel)."""
    output = frame.copy()
    h, w = output.shape[:2]

    for x1, y1, x2, y2, confidence, _class_id in boxes:
        x1 = max(0, min(w - 1, int(x1)))
        y1 = max(0, min(h - 1, int(y1)))
        x2 = max(0, min(w - 1, int(x2)))
        y2 = max(0, min(h - 1, int(y2)))
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 220, 90), 2)
        label = f"PERSON {float(confidence):.2f}"
        label_y = max(20, y1 - 8)
        cv2.putText(output, label, (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 90), 2, cv2.LINE_AA)

    # Only one video image is drawn. The black header is an overlay, not a panel.
    cv2.rectangle(output, (0, 0), (w, 46), (25, 25, 25), -1)
    cv2.putText(output, f"ICA-CA E1  |  People: {len(boxes)}  |  {elapsed:.2f}s/frame",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 2, cv2.LINE_AA)
    return output


def main():
    parser = argparse.ArgumentParser(description="Single-view ICA-CA E1 webcam")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:0")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--img-size", type=int, default=416,
                        help="Inference resolution: 416 faster; 640 closer to trained setting")
    parser.add_argument("--save", action="store_true", help="Record annotated RGB video")
    parser.add_argument("--no-display", action="store_true", help="Headless test mode")
    parser.add_argument("--max-frames", type=int, default=0, help="0 means unlimited")
    args = parser.parse_args()
    if args.img_size < 64 or args.img_size % 32:
        parser.error("--img-size must be >= 64 and divisible by 32")
    if not 0 < args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if args.max_frames < 0:
        parser.error("--max-frames must be >= 0")

    # Keep the real, frozen dual-stream model and its preprocessing intact.
    options = SimpleNamespace(
        repo=ROOT, weights=WEIGHTS, device=args.device,
        img_size=args.img_size, conf=args.conf, iou=0.50,
        pseudo_thermal=True, pseudo_rgb=False, resize_thermal=False,
        display_width=640,
    )
    print("Loading ICA-CA E1 trained model...")
    runtime = load_detector(options)

    # Open exactly ONE physical camera.
    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError("Cannot open webcam. Check camera permissions or try --camera 1.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    writer = None
    processed = 0
    print("ONE RGB camera view. Press Q to quit; S to save an image.")
    print("Pseudo-thermal is internal only; this is NOT true thermal imaging.")
    print(f"Inference size: {args.img_size}. CPU inference may still be slow.")

    try:
        while True:
            ok, rgb_frame = camera.read()
            if not ok:
                print("Could not read camera frame.")
                break

            # Grayscale pseudo-thermal is generated INSIDE the model pipeline.
            rgb, pseudo_thermal = ensure_pair(rgb_frame, None, options)
            start = time.perf_counter()
            boxes = infer(rgb, pseudo_thermal, options, runtime)
            elapsed = time.perf_counter() - start
            output = annotate_rgb(rgb, boxes, elapsed)
            processed += 1

            if args.save:
                if writer is None:
                    height, width = output.shape[:2]
                    writer = cv2.VideoWriter(
                        str(OUTPUTS / "single_rgb_webcam_demo.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError("Could not create video recording")
                writer.write(output)

            if processed == 1 or processed % 10 == 0:
                print(f"Frame {processed}: people={len(boxes)}, time={elapsed:.2f}s", flush=True)

            if not args.no_display:
                cv2.imshow("ICA-CA E1 | ONE RGB webcam", output)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    path = OUTPUTS / f"single_view_{processed:05d}.jpg"
                    if cv2.imwrite(str(path), output):
                        print("Saved screenshot:", path)

            if args.max_frames and processed >= args.max_frames:
                break
    finally:
        camera.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
    print(f"Done. Processed {processed} frame(s).")


if __name__ == "__main__":
    main()
