"""
Helper to locate the HP bar region in the game frame.

Run with the game open at full HP:
    python data/find_hp_bar.py

Opens an interactive OpenCV window with a live zoom inset showing 6x
magnification around the cursor for pixel-precise clicking.

Controls:
    Left-click  — mark corner point (need exactly 2)
    r           — reset points
    +/-         — increase / decrease zoom level (default 6x)
    q / Esc     — quit and print region
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from env.screen_capture import ScreenCapture

points  = []
cursor  = [0, 0]
zoom    = [6]         # mutable so closure can update it

INSET_RADIUS = 40     # original pixels around cursor shown in inset
INSET_SIZE   = 280    # inset display size in pixels (square)
INSET_MARGIN = 10     # margin from window edge


def on_mouse(event, x, y, flags, param):
    cursor[0], cursor[1] = x, y
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"  Point {len(points)}: ({x}, {y})")
        if len(points) == 2:
            x1, y1 = points[0]
            x2, y2 = points[1]
            rx, ry = min(x1, x2), min(y1, y2)
            rw, rh = abs(x2 - x1), abs(y2 - y1)
            print(f"\n>>> HP_BAR_REGION = ({rx}, {ry}, {rw}, {rh})")
            print(">>> Paste this into vampire_env.py HP_BAR_REGION\n")


def draw_inset(canvas, original, cx, cy, radius, size, zoom_level):
    """Overlay a zoomed inset of `original` around (cx, cy) onto canvas."""
    h, w = original.shape[:2]
    ch, cw = canvas.shape[:2]

    x1 = max(cx - radius, 0)
    y1 = max(cy - radius, 0)
    x2 = min(cx + radius, w)
    y2 = min(cy + radius, h)
    if x2 <= x1 or y2 <= y1:
        return

    crop = original[y1:y2, x1:x2]
    inset = cv2.resize(crop, (size, size), interpolation=cv2.INTER_NEAREST)

    # Crosshair at center
    cx_inset = int((cx - x1) / (x2 - x1) * size)
    cy_inset = int((cy - y1) / (y2 - y1) * size)
    cv2.line(inset, (cx_inset, 0), (cx_inset, size), (0, 255, 255), 1)
    cv2.line(inset, (0, cy_inset), (size, cy_inset), (0, 255, 255), 1)

    # Border
    cv2.rectangle(inset, (0, 0), (size - 1, size - 1), (255, 255, 0), 2)

    # Label
    label = f"{zoom_level}x zoom  cursor=({cx},{cy})"
    cv2.putText(inset, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (255, 255, 0), 1, cv2.LINE_AA)

    # Place in bottom-right corner
    ox = cw - size - INSET_MARGIN
    oy = ch - size - INSET_MARGIN
    canvas[oy:oy + size, ox:ox + size] = inset


def main():
    cap = ScreenCapture()
    original = cap.grab()
    cap.close()

    cv2.namedWindow("Find HP Bar", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Find HP Bar", on_mouse)

    print("Move cursor over HP bar — zoom inset shows 6x magnification.")
    print("Click top-left then bottom-right corners. Press r to reset, q to quit.")
    print(f"Frame size: {original.shape[1]}x{original.shape[0]}")

    while True:
        canvas = original.copy()

        # Draw clicked points and rectangle
        for p in points:
            cv2.circle(canvas, p, 4, (0, 255, 0), -1)
            cv2.circle(canvas, p, 5, (0, 0, 0), 1)
        if len(points) == 2:
            cv2.rectangle(canvas, points[0], points[1], (0, 255, 0), 2)

        # Crosshair at cursor
        cx, cy = cursor
        cv2.line(canvas, (cx - 15, cy), (cx + 15, cy), (0, 200, 255), 1)
        cv2.line(canvas, (cx, cy - 15), (cx, cy + 15), (0, 200, 255), 1)

        # Zoom inset
        radius = max(INSET_SIZE // (2 * zoom[0]), 5)
        draw_inset(canvas, original, cx, cy, radius, INSET_SIZE, zoom[0])

        # Instructions overlay
        cv2.putText(canvas, "+/-: zoom  r: reset  q: quit",
                    (8, canvas.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        cv2.imshow("Find HP Bar", canvas)

        key = cv2.waitKey(16) & 0xFF
        if key == ord('r'):
            points.clear()
            print("Reset.")
        elif key in (ord('q'), 27):
            break
        elif key in (ord('+'), ord('=')):
            zoom[0] = min(zoom[0] + 1, 16)
            print(f"Zoom: {zoom[0]}x")
        elif key == ord('-'):
            zoom[0] = max(zoom[0] - 1, 2)
            print(f"Zoom: {zoom[0]}x")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
