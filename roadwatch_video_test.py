import os
import sys
import time
import cv2

BASE = os.path.dirname(os.path.abspath(__file__))
LIVE_DIR = os.path.join(BASE, "member1_backend", "RoadWatchAI_Member1_Backend")
VIDEO = os.path.join(os.environ["USERPROFILE"], "Downloads", "clip_04.mp4")
WEIGHTS = os.path.join(BASE, "yolo11n.pt")

sys.path.insert(0, LIVE_DIR)

import roadwatch_live_v4_fixed as live

def main():
    if not os.path.isfile(VIDEO):
        print("ERROR: Video not found:", VIDEO)
        return

    if not os.path.isfile(WEIGHTS):
        print("ERROR: YOLO weights not found:", WEIGHTS)
        return

    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        print("ERROR: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if not fps or fps < 1:
        fps = 30.0

    print("=" * 55)
    print("ROADWATCH AI - OFFLINE VIDEO TEST")
    print("=" * 55)
    print("Video:", VIDEO)
    print("Resolution:", W, "x", H)
    print("FPS:", round(fps, 2))
    print("Frames:", total)
    print("Duration:", round(total / fps, 2), "seconds")

    print("\nLoading YOLO...")
    cfg = live.rw.Config()
    cfg.popup_seconds = 2.0
    lcfg = live.LiveConfig()

    detector = live.rw.YoloDetector(WEIGHTS, 0.25, 640)

    print("Preparing background reference frames...")
    refs = []

    for i in range(min(20, total)):
      cap.set(cv2.CAP_PROP_POS_FRAMES, i)
      ok, frame = cap.read()
      if ok and frame is not None:
        refs.append(frame.copy())

    if len(refs) < 5:
        print("ERROR: Not enough reference frames.")
        cap.release()
        return

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    monitor = live.LiveMonitor(refs, fps, W, H, cfg, lcfg, debug=True)

    print("\nStarting video analysis. Press Q to stop.")
    print("-" * 55)

    processed = 0
    start = time.monotonic()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detections = detector(frame)
        now = time.monotonic()

        monitor.process(frame, detections, now)
        monitor.render(frame, now, fps)

        cv2.imshow(live.WINDOW_NAME, frame)

        processed += 1
        if processed % 30 == 0:
            print("Processed:", processed, "/", total,
                  "| Incidents:", len(monitor.incidents))

        if live.is_quit_key(cv2.waitKey(1) & 0xFF):
            break

    print("\n" + "=" * 55)
    print("VIDEO ANALYSIS FINISHED")
    print("Frames processed:", processed)
    print("Incidents reported:", len(monitor.incidents))
    print("Suspect vehicle IDs:", sorted(monitor.suspect_ids))
    print("Processing time:", round(time.monotonic() - start, 2), "seconds")
    print("=" * 55)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
