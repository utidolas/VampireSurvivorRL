"""
Diagnostic: verify Arcana GET-button detection.

Run with the Arcana / Randomazzo screen visible in-game:
    python data/find_arcana_button.py

Opens a live window with:
  - Green overlay on pixels detected as "GET button green"
  - Red rectangle showing the current ARCANA_GET_* detection region
  - Ratio readout (need > ARCANA_GREEN_RATIO to trigger)

Controls:
    WASD  — nudge detection region (left/right/up/down edge by 1% each press)
    r     — reset to defaults
    p     — print current ARCANA_GET_* values (paste into vampire_env.py)
    q     — quit
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from env.screen_capture import ScreenCapture
from env.vampire_env import (
    ARCANA_GET_Y0, ARCANA_GET_Y1,
    ARCANA_GET_X0, ARCANA_GET_X1,
    ARCANA_GREEN_RATIO,
)

DEFAULTS = dict(y0=ARCANA_GET_Y0, y1=ARCANA_GET_Y1,
                x0=ARCANA_GET_X0, x1=ARCANA_GET_X1)
region = dict(**DEFAULTS)
STEP = 0.01


def detect(frame, r):
    fh, fw = frame.shape[:2]
    y0, y1 = int(fh * r['y0']), int(fh * r['y1'])
    x0, x1 = int(fw * r['x0']), int(fw * r['x1'])
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0, frame.copy()
    g = roi[:, :, 1].astype(np.int32)
    rv = roi[:, :, 2].astype(np.int32)
    b = roi[:, :, 0].astype(np.int32)
    mask = (g > 120) & (rv < 110) & (b < 110) & (g > rv + 40) & (g > b + 40)
    ratio = float(mask.sum()) / (roi.shape[0] * roi.shape[1])

    vis = frame.copy()
    # Green overlay on detected pixels
    overlay_roi = vis[y0:y1, x0:x1]
    overlay_roi[mask] = [0, 255, 0]
    # Red detection region border
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255), 2)
    return ratio, vis


def main():
    cap = ScreenCapture()
    cv2.namedWindow("Arcana GET detection", cv2.WINDOW_NORMAL)
    print("Run with Arcana screen visible. Green = detected green pixels.")
    print("WASD = nudge region, r = reset, p = print values, q = quit")

    while True:
        frame = cap.grab()
        ratio, vis = detect(frame, region)
        triggered = ratio > ARCANA_GREEN_RATIO
        colour = (0, 200, 0) if triggered else (0, 100, 255)
        label = (f"ratio={ratio:.3f}  threshold={ARCANA_GREEN_RATIO}  "
                 f"{'DETECTED' if triggered else 'not detected'}")
        cv2.putText(vis, label, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2, cv2.LINE_AA)
        cv2.imshow("Arcana GET detection", vis)

        key = cv2.waitKey(50) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('r'):
            region.update(**DEFAULTS)
            print("Reset to defaults.")
        elif key == ord('p'):
            print(f"\nARCANA_GET_Y0 = {region['y0']:.2f}")
            print(f"ARCANA_GET_Y1 = {region['y1']:.2f}")
            print(f"ARCANA_GET_X0 = {region['x0']:.2f}")
            print(f"ARCANA_GET_X1 = {region['x1']:.2f}")
            print(f"  → ratio was {ratio:.4f}\n")
        elif key == ord('w'):
            region['y0'] = max(0.0, region['y0'] - STEP)
        elif key == ord('s'):
            region['y0'] = min(region['y1'] - STEP, region['y0'] + STEP)
        elif key == ord('a'):
            region['x0'] = max(0.0, region['x0'] - STEP)
        elif key == ord('d'):
            region['x0'] = min(region['x1'] - STEP, region['x0'] + STEP)

    cap.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
