"""
Layer-by-layer diagnostic of the perception pipeline.
Run with the game open and in gameplay (not menu).

    python eval/diagnose.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def main():
    print("=" * 60)
    print("PERCEPTION PIPELINE DIAGNOSTIC")
    print("=" * 60)

    # ---- Layer 1: Screen Capture ----
    print("\n[1/4] Screen Capture...")
    try:
        from env.screen_capture import ScreenCapture
        cap = ScreenCapture()
        frame = cap.grab()
        h, w = frame.shape[:2]
        mean_brightness = frame.mean()
        print(f"  OK — frame shape: {w}x{h}, mean brightness: {mean_brightness:.1f}")
        if mean_brightness < 10:
            print("  WARNING: frame is nearly black! Check Screen Recording permission.")
        import cv2
        cv2.imwrite(str(ROOT / "eval" / "diag_frame.png"), frame)
        print(f"  Saved frame to eval/diag_frame.png — open it and verify it shows gameplay")
        cap.close()
    except Exception as e:
        print(f"  FAILED: {e}")
        return

    # ---- Layer 2: YOLO weights ----
    print("\n[2/4] YOLO weights...")
    from env.object_detector import WEIGHTS_PATH
    if WEIGHTS_PATH.exists():
        size_mb = WEIGHTS_PATH.stat().st_size / 1024 / 1024
        print(f"  OK — found at {WEIGHTS_PATH} ({size_mb:.1f} MB)")
    else:
        print(f"  MISSING — no file at {WEIGHTS_PATH}")
        print(f"  Copy your trained weights: cp models/yolo_vampire/run1/weights/best.pt {WEIGHTS_PATH}")
        return

    # ---- Layer 3: YOLO inference ----
    print("\n[3/4] YOLO inference on captured frame...")
    try:
        from ultralytics import YOLO
        model = YOLO(str(WEIGHTS_PATH))

        # Run with low confidence to see if anything is detected at all
        results = model.predict(source=frame, conf=0.18, verbose=False)
        boxes = results[0].boxes if results else []
        n_detections = len(boxes)
        print(f"  Detections (conf >= 0.10): {n_detections}")

        if n_detections == 0:
            print("  WARNING: ZERO detections even at 0.10 confidence!")
            print("  Possible causes:")
            print("    - YOLO was trained on different resolution images than screen capture produces")
            print("    - Training data didn't have enough variety")
            print("    - Game wasn't showing gameplay when frame was captured")
        else:
            from env.object_detector import CLASS_NAMES
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                print(f"    {label:15s}  conf={conf:.3f}  box=({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})")

        # Save annotated image
        annotated = results[0].plot()
        cv2.imwrite(str(ROOT / "eval" / "diag_detections.png"), annotated)
        print(f"\n  Saved annotated frame to eval/diag_detections.png")

    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        return

    # ---- Layer 4: ObjectDetector wrapper ----
    print("\n[4/4] ObjectDetector wrapper...")
    try:
        from env.object_detector import ObjectDetector
        detector = ObjectDetector(conf=0.18)
        state = detector.detect(frame)
        print(f"  player:    {'detected at ({:.2f},{:.2f})'.format(state.player.x, state.player.y) if state.player else 'NOT FOUND'}")
        print(f"  enemies:   {len(state.enemies)}")
        print(f"  xp_gems:   {len(state.xp_gems)}")
        print(f"  level_up:  {len(state.level_up_cards)}")

        obs = state.to_observation_vector()
        nonzero = (obs != 0).sum()
        print(f"  obs vector: {len(obs)} dims, {nonzero} non-zero")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()

    # ---- Layer 5: HP bar ----
    print("\n[5/5] HP bar detection...")
    from env.vampire_env import HP_BAR_REGION, HP_RED_THRESHOLD
    import numpy as np
    x, y, w, h = HP_BAR_REGION
    roi = frame[y:y+h, x:x+w]
    red   = roi[:, :, 2].astype(np.int16)
    green = roi[:, :, 1].astype(np.int16)
    blue  = roi[:, :, 0].astype(np.int16)
    is_red = (red > HP_RED_THRESHOLD) & (red > green + 100) & (red > blue + 50)
    hp = is_red.sum() / is_red.size if is_red.size > 0 else 0
    print(f"  HP region: ({x},{y}) {w}x{h}  → HP ratio: {hp:.3f}")
    if hp < 0.05:
        print("  WARNING: HP reads ~0! Either player is dead or HP_BAR_REGION is wrong.")
    cv2.imwrite(str(ROOT / "eval" / "diag_hp_roi.png"), roi)
    print(f"  Saved HP bar crop to eval/diag_hp_roi.png")

    print("\n" + "=" * 60)
    print("DONE — check eval/diag_frame.png, diag_detections.png, diag_hp_roi.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
