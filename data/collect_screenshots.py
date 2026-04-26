"""
Screenshot collector for YOLO training data.

Captures one frame every N seconds while Vampire Survivors is running.
Saves to data/screenshots/raw/ for manual labeling in Label Studio or Roboflow.

Usage:
    python data/collect_screenshots.py --interval 3 --count 500
    # Then label images at https://app.roboflow.com or https://labelstud.io
    # Export in YOLO format → data/screenshots/train/ and data/screenshots/val/
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

RAW_DIR = ROOT / "data" / "screenshots" / "raw"


def collect(interval: float, count: int):
    from env.screen_capture import ScreenCapture
    import cv2

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing = len(list(RAW_DIR.glob("*.png")))
    print(f"Saving {count} screenshots to {RAW_DIR}  (interval={interval}s)")
    print(f"Existing files: {existing}. New files will be numbered from {existing}.")
    print("Start the game and press Ctrl+C to stop early.\n")

    cap = ScreenCapture()
    saved = 0
    try:
        while saved < count:
            frame = cap.grab()
            path = RAW_DIR / f"{existing + saved:05d}.png"
            cv2.imwrite(str(path), frame)
            saved += 1
            print(f"\r  {saved}/{count}", end="", flush=True)
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        cap.close()

    print(f"\nDone. Saved {saved} screenshots to {RAW_DIR}")
    print("Next step: label images in Roboflow/Label Studio, then export YOLO format.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=3.0, help="seconds between captures")
    parser.add_argument("--count",    type=int,   default=500)
    args = parser.parse_args()
    collect(args.interval, args.count)


if __name__ == "__main__":
    main()
