import argparse
import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENGINE_PATH = Path.home() / "Downloads" / "roadwatch_engine.py"
WEIGHTS_PATH = PROJECT_ROOT / "yolo11n.pt"

sys.path.insert(0, str(PROJECT_ROOT))

from integration.engine_bridge import EngineAccidentBridge


def load_engine():
    if not ENGINE_PATH.is_file():
        raise FileNotFoundError(f"Engine not found: {ENGINE_PATH}")

    spec = importlib.util.spec_from_file_location(
        "roadwatch_engine", ENGINE_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load RoadWatch engine.")

    engine_module = importlib.util.module_from_spec(spec)
    sys.modules["roadwatch_engine"] = engine_module
    spec.loader.exec_module(engine_module)
    return engine_module


def main():
    parser = argparse.ArgumentParser(
        description="RoadWatch AI integrated live monitoring"
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--backend",
        choices=["auto", "dshow", "msmf", "any"],
        default="auto"
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if not WEIGHTS_PATH.is_file():
        print(f"YOLO weights not found: {WEIGHTS_PATH}")
        return 1

    print("=" * 58)
    print("ROADWATCH AI - INTEGRATED LIVE MONITORING")
    print("=" * 58)
    print("Engine:", ENGINE_PATH)
    print("YOLO weights:", WEIGHTS_PATH)
    print("Camera ID: CAM001")
    print("Email recipient: configured SENDER_EMAIL")
    print("Press Q in the camera window to stop.")
    print("=" * 58)

    engine_module = load_engine()
    bridge = EngineAccidentBridge(camera_id="CAM001")
    engine_ref = {"instance": None}

    # Preserve the original engine methods and webcam loop.
    original_init = engine_module.Engine.__init__
    original_process = engine_module.Engine.process

    def tracked_init(self, *init_args, **init_kwargs):
        original_init(self, *init_args, **init_kwargs)
        engine_ref["instance"] = self

    def integrated_process(self, frame, raw_dets, timestamp):
        result = original_process(self, frame, raw_dets, timestamp)
        bridge.process_events(self)
        return result

    engine_module.Engine.__init__ = tracked_init
    engine_module.Engine.process = integrated_process

    engine_args = [
        "--webcam",
        "--weights", str(WEIGHTS_PATH),
        "--camera", str(args.camera),
        "--backend", args.backend,
        "--width", str(args.width),
        "--height", str(args.height),
    ]

    if args.debug:
        engine_args.append("--debug")

    try:
        result = engine_module.main(engine_args)

        # Catch events finalized when the webcam loop calls Engine.finish().
        instance = engine_ref["instance"]
        if instance is not None:
            bridge.process_events(instance)

        return result

    finally:
        # Restore methods even if monitoring exits with an error.
        engine_module.Engine.__init__ = original_init
        engine_module.Engine.process = original_process


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nMonitoring interrupted.")
        sys.exit(0)
    except Exception as error:
        print(f"\nIntegrated monitoring failed: {error}")
        raise
