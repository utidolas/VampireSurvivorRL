"""
Interactive tool: click on the DIE and GET buttons of the Arcana screen
to record their positions as fractions of the game window.

Usage — with the Arcana/Randomazzo screen visible in-game:
    python data/find_arcana_buttons.py

Controls:
    Left-click (1st)  — mark the DIE button center  (shown in blue)
    Left-click (2nd)  — mark the GET button center  (shown in green)
    r                 — reset both points
    p                 — print current values (paste into vampire_env.py)
    +/-               — zoom inset level
    q / Esc           — quit

The tool outputs fractional coordinates (0.0–1.0) that work at any window
resolution.  Paste the printed block into vampire_env.py to update
ARCANA_DIE_X / ARCANA_DIE_Y / ARCANA_GET_CLICK_X / ARCANA_GET_CLICK_Y.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from env.screen_capture import ScreenCapture

# Labels and colours for the two buttons
BUTTONS = [
    {"name": "DIE",  "color": (255, 100,  0)},   # blue-ish (BGR)
    {"name": "GET",  "color": (0,   200, 50)},   # green
]

points  = []          # list of (x, y) in frame pixels
cursor  = [0, 0]
zoom    = [6]

INSET_RADIUS = 40
INSET_SIZE   = 280
INSET_MARGIN = 10


def frac(pt, frame_shape):
    """Convert pixel (x, y) to (frac_x, frac_y) relative to frame."""
    h, w = frame_shape[:2]
    return pt[0] / w, pt[1] / h


def on_mouse(event, x, y, flags, param):
    cursor[0], cursor[1] = x, y
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
        points.append((x, y))
        btn = BUTTONS[len(points) - 1]
        fx, fy = frac((x, y), param["shape"])
        print(f"  {btn['name']} button: pixel=({x},{y})  "
              f"fraction=({fx:.3f}, {fy:.3f})")
        if len(points) == 2:
            _print_values(param["shape"])


def _print_values(shape):
    if len(points) < 2:
        print("Need both points first.")
        return
    die_fx, die_fy = frac(points[0], shape)
    get_fx, get_fy = frac(points[1], shape)
    print("\n" + "=" * 55)
    print("Paste into env/vampire_env.py:")
    print(f"ARCANA_DIE_X       = {die_fx:.3f}")
    print(f"ARCANA_DIE_Y       = {die_fy:.3f}")
    print(f"ARCANA_GET_CLICK_X = {get_fx:.3f}")
    print(f"ARCANA_GET_CLICK_Y = {get_fy:.3f}")
    print("=" * 55 + "\n")


def draw_inset(canvas, original, cx, cy, radius, size, zoom_level):
    h, w = original.shape[:2]
    ch, cw = canvas.shape[:2]
    x1 = max(cx - radius, 0);  y1 = max(cy - radius, 0)
    x2 = min(cx + radius, w);  y2 = min(cy + radius, h)
    if x2 <= x1 or y2 <= y1:
        return
    crop  = original[y1:y2, x1:x2]
    inset = cv2.resize(crop, (size, size), interpolation=cv2.INTER_NEAREST)
    cx_i  = int((cx - x1) / (x2 - x1) * size)
    cy_i  = int((cy - y1) / (y2 - y1) * size)
    cv2.line(inset, (cx_i, 0), (cx_i, size), (0, 255, 255), 1)
    cv2.line(inset, (0, cy_i), (size, cy_i), (0, 255, 255), 1)
    cv2.rectangle(inset, (0, 0), (size - 1, size - 1), (255, 255, 0), 2)
    label = f"{zoom_level}x  ({cx},{cy})"
    cv2.putText(inset, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (255, 255, 0), 1, cv2.LINE_AA)
    ox = cw - size - INSET_MARGIN
    oy = ch - size - INSET_MARGIN
    canvas[oy:oy + size, ox:ox + size] = inset


def main():
    cap     = ScreenCapture()
    frame   = cap.grab()
    cap.close()

    win_name = "Find Arcana Buttons"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, on_mouse, {"shape": frame.shape})

    print(f"Frame: {frame.shape[1]}×{frame.shape[0]}")
    print("1st click = DIE button centre  |  2nd click = GET button centre")
    print("r=reset  p=print  +/-=zoom  q=quit")

    while True:
        canvas = frame.copy()

        # Draw clicked points
        for i, pt in enumerate(points):
            col  = BUTTONS[i]["color"]
            name = BUTTONS[i]["name"]
            cv2.circle(canvas, pt, 8,  col, -1)
            cv2.circle(canvas, pt, 9,  (0, 0, 0), 1)
            cv2.putText(canvas, name, (pt[0] + 12, pt[1] + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            fx, fy = frac(pt, frame.shape)
            cv2.putText(canvas, f"({fx:.3f}, {fy:.3f})",
                        (pt[0] + 12, pt[1] + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)

        # Crosshair
        cx, cy = cursor
        cv2.line(canvas, (cx - 18, cy), (cx + 18, cy), (0, 220, 255), 1)
        cv2.line(canvas, (cx, cy - 18), (cx, cy + 18), (0, 220, 255), 1)

        # Status
        remaining = 2 - len(points)
        msg = (f"Click {BUTTONS[len(points)]['name']} button"
               if remaining > 0 else "Both marked — press p to print, r to reset")
        cv2.putText(canvas, msg, (8, canvas.shape[0] - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(canvas, "r=reset  p=print  +/-=zoom  q=quit",
                    (8, canvas.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

        # Zoom inset
        radius = max(INSET_SIZE // (2 * zoom[0]), 5)
        draw_inset(canvas, frame, cx, cy, radius, INSET_SIZE, zoom[0])

        cv2.imshow(win_name, canvas)
        key = cv2.waitKey(16) & 0xFF

        if key in (ord('q'), 27):
            break
        elif key == ord('r'):
            points.clear()
            print("Reset.")
        elif key == ord('p'):
            _print_values(frame.shape)
        elif key in (ord('+'), ord('=')):
            zoom[0] = min(zoom[0] + 1, 16)
        elif key == ord('-'):
            zoom[0] = max(zoom[0] - 1, 2)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
