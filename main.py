import argparse
import json
import os
import sys
import shutil
from src.pipeline import VisitorCounterPipeline


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Katomaran AI Hackathon: Face-based Production Visitor Counter Pipeline"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to input video file (e.g., data/sample_video.mp4)"
    )
    parser.add_argument(
        "--rtsp",
        type=str,
        default=None,
        help="RTSP live camera stream URL (e.g., rtsp://user:pass@ip:554/stream)"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="USB Webcam index (e.g., 0)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="Path to pipeline config file (default: config.json)"
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Run using unmodified baseline settings (config_baseline.json)"
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Show live video window with bounding boxes and analytics overlay"
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=None,
        help="Override detection_frame_skip parameter"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clear prior database, logs, and out/events.jsonl before starting"
    )

    return parser.parse_args()


def clean_previous_artifacts(config: dict):
    logging_cfg = config.get("logging", {})
    jsonl_path = logging_cfg.get("jsonl_path", "out/events.jsonl")
    log_file_path = logging_cfg.get("log_file_path", "logs/events.log")
    db_path = logging_cfg.get("database_path", "visitors.db")
    crop_dir = logging_cfg.get("crop_dir", "logs")

    if os.path.exists(jsonl_path):
        os.remove(jsonl_path)
    if os.path.exists(log_file_path):
        os.remove(log_file_path)
    if os.path.exists(db_path):
        os.remove(db_path)
    # Remove SQLite WAL files if any
    for wal_suffix in ["-wal", "-shm"]:
        if os.path.exists(db_path + wal_suffix):
            os.remove(db_path + wal_suffix)
            
    # Clean entries and exits dirs
    for sub in ["entries", "exits"]:
        target = os.path.join(crop_dir, sub)
        if os.path.exists(target):
            shutil.rmtree(target, ignore_errors=True)

    print("[Setup] Cleaned previous database, event logs, and crop directories.")


def main():
    args = parse_arguments()

    config_path = "config_baseline.json" if args.baseline else args.config
    if not os.path.exists(config_path):
        print(f"[Error] Configuration file '{config_path}' not found.", file=sys.stderr)
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # Apply CLI overrides
    if args.display:
        config["display"] = True
    if args.skip is not None:
        config["detection_frame_skip"] = args.skip

    if args.clean:
        clean_previous_artifacts(config)

    # Determine video source
    source = None
    if args.video:
        source = args.video
    elif args.rtsp:
        source = args.rtsp
    elif args.camera is not None:
        source = str(args.camera)
    else:
        # Fallback to default sample video if present
        default_video = "data/sample_video.mp4"
        if os.path.exists(default_video):
            source = default_video
            print(f"[Info] No source provided. Defaulting to: {default_video}")
        else:
            print("[Error] No input specified. Provide --video <path>, --rtsp <url>, or --camera <id>.", file=sys.stderr)
            sys.exit(1)

    print("=" * 60)
    print(f" Katomaran Visitor Counter Challenge - {config.get('pipeline_name')}")
    print(f" Source: {source}")
    print(f" Config: {config_path}")
    print(f" Backend: {config.get('models', {}).get('detector_backend')}")
    print(f" Detection Frame Skip: {config.get('detection_frame_skip')}")
    print("=" * 60)

    pipeline = VisitorCounterPipeline(config=config)
    summary = pipeline.process_source(source=source)

    print("\n" + "=" * 60)
    print(" EXECUTION SUMMARY")
    print("=" * 60)
    print(f" Frames Processed : {summary['total_frames_processed']}")
    print(f" Elapsed Time     : {summary['elapsed_time_s']} s")
    print(f" Average FPS      : {summary['fps']}")
    print(f" Average Latency  : {summary['avg_latency_ms']} ms / frame")
    print(f" Unique Visitors  : {summary['unique_visitors']}")
    print(f" Total Entries    : {summary['total_entries']}")
    print(f" Total Exits      : {summary['total_exits']}")
    print("=" * 60)
    print(f" Output logged to : {config.get('logging', {}).get('jsonl_path')}")
    print(f" Database saved to: {config.get('logging', {}).get('database_path')}")
    print(f" To evaluate, run : python eval.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
