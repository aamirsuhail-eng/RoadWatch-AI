import importlib.util
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import av
from streamlit_webrtc import VideoProcessorBase

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = PROJECT_ROOT / "roadwatch_engine.py"
WEIGHTS_PATH = PROJECT_ROOT / "yolo11n.pt"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from integration.engine_bridge import EngineAccidentBridge


def load_engine_module():
    if not ENGINE_PATH.is_file():
        raise FileNotFoundError(f"Original engine not found: {ENGINE_PATH}")

    spec = importlib.util.spec_from_file_location(
        "roadwatch_engine", ENGINE_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load original RoadWatch engine.")

    module = importlib.util.module_from_spec(spec)
    sys.modules["roadwatch_engine"] = module
    spec.loader.exec_module(module)
    return module


class RoadWatchDashboardProcessor(VideoProcessorBase):
    def __init__(self):
        if not WEIGHTS_PATH.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {WEIGHTS_PATH}")

        self.module = load_engine_module()

        self.cfg = self.module.EngineConfig(
            conf=0.25,
            imgsz=640,
            analysis_fps=15.0,
            confirm_score=3.0,
            uncertain_score=1.5,
        )

        self.detector = self.module.YoloDetector(
            str(WEIGHTS_PATH),
            self.cfg.conf,
            self.cfg.imgsz,
        )

        self.bridge = EngineAccidentBridge(camera_id="CAM001")
        self.engine = None
        self.started_at = time.monotonic()
        self.last_frame_at = time.monotonic()
        self.processing_fps = 0.0

        self.alert_queue = queue.Queue()
        self.queued_event_ids = set()

        self.alert_thread = threading.Thread(
            target=self._alert_worker,
            daemon=True,
        )
        self.alert_thread.start()

    def _alert_worker(self):
        while True:
            event = self.alert_queue.get()
            try:
                # The bridge receives only the confirmed event.
                self.bridge.process_events(
                    SimpleNamespace(events=[event])
                )
            except Exception as error:
                print("RoadWatch background alert error:", error)
            finally:
                self.alert_queue.task_done()

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        height, width = image.shape[:2]

        if self.engine is None:
            self.engine = self.module.Engine(width, height, self.cfg)

        now = time.monotonic() - self.started_at

        detections = self.detector(image)
        self.engine.process(image, detections, now)

        # Queue each confirmed event once; email and hospital lookup
        # run separately from the video-processing callback.
        for event in self.engine.events:
            if event.status == "CONFIRMED" and event.eid not in self.queued_event_ids:
                self.queued_event_ids.add(event.eid)
                self.alert_queue.put(event)

        current = time.monotonic()
        elapsed = max(current - self.last_frame_at, 1e-6)
        measured_fps = 1.0 / elapsed

        if self.processing_fps == 0.0:
            self.processing_fps = measured_fps
        else:
            self.processing_fps = (
                0.9 * self.processing_fps + 0.1 * measured_fps
            )

        self.last_frame_at = current

        self.module.render(
            image,
            self.engine,
            now,
            self.processing_fps,
            "DASHBOARD LIVE",
        )

        return av.VideoFrame.from_ndarray(image, format="bgr24")
