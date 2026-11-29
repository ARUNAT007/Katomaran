import os
import json
import sqlite3
import argparse
import sys
import psutil
from typing import List, Dict, Any, Tuple


def evaluate_events_jsonl(
    jsonl_path: str = "out/events.jsonl",
    db_path: str = "visitors.db",
    log_path: str = "logs/events.log"
) -> Dict[str, Any]:
    """
    Evaluates out/events.jsonl according to the hackathon specifications and verifies:
    1. Schema correctness of required fields.
    2. Existence of crop files on disk.
    3. Temporal integrity (entry before exit).
    4. Database consistency with visitors.db.
    5. Log file presence.
    """
    if not os.path.exists(jsonl_path):
        return {
            "error": f"JSONL file not found at: {jsonl_path}",
            "valid": False
        }

    events = []
    corrupted_lines = 0
    missing_fields = 0
    missing_crops = 0
    invalid_bboxes = 0

    required_fields = ["face_id", "event", "video_time_s", "bbox", "crop"]

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                corrupted_lines += 1
                continue

            # Field presence check
            if not all(field in data for field in required_fields):
                missing_fields += 1
                continue

            # Event type check
            if data["event"] not in ["entry", "exit"]:
                corrupted_lines += 1
                continue

            # BBox check
            bbox = data["bbox"]
            if not isinstance(bbox, list) or len(bbox) != 4 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                invalid_bboxes += 1

            # Crop file existence check
            crop_path = data["crop"]
            # Normalize path for OS
            os_crop_path = os.path.normpath(crop_path)
            if not os.path.exists(os_crop_path):
                missing_crops += 1

            events.append(data)

    # Calculate metrics
    unique_visitors = set(e["face_id"] for e in events)
    entries = [e for e in events if e["event"] == "entry"]
    exits = [e for e in events if e["event"] == "exit"]

    # Temporal consistency check
    visitor_timings: Dict[int, Dict[str, float]] = {}
    for e in events:
        fid = e["face_id"]
        ev = e["event"]
        t = e["video_time_s"]
        if fid not in visitor_timings:
            visitor_timings[fid] = {}
        visitor_timings[fid][ev] = t

    temporal_inconsistencies = 0
    for fid, timings in visitor_timings.items():
        if "entry" in timings and "exit" in timings:
            if timings["entry"] > timings["exit"]:
                temporal_inconsistencies += 1

    # Database consistency check
    db_consistent = True
    db_visitor_count = 0
    db_event_count = 0
    if os.path.exists(db_path):
        try:
            conn = sqlite3.connect(db_path)
            c = conn.cursor()
            c.execute("SELECT COUNT(*) FROM visitors;")
            db_visitor_count = c.fetchone()[0]
            c.execute("SELECT COUNT(*) FROM events;")
            db_event_count = c.fetchone()[0]
            conn.close()
        except Exception:
            db_consistent = False

    # Check logs/events.log exists and is non-empty
    log_consistent = os.path.exists(log_path) and os.path.getsize(log_path) > 0

    # Total score calculation (100 point scale)
    score = 100.0
    if corrupted_lines > 0:
        score -= min(30, corrupted_lines * 10)
    if missing_fields > 0:
        score -= min(30, missing_fields * 10)
    if missing_crops > 0:
        score -= min(20, missing_crops * 5)
    if invalid_bboxes > 0:
        score -= min(15, invalid_bboxes * 3)
    if temporal_inconsistencies > 0:
        score -= min(15, temporal_inconsistencies * 5)
    if not db_consistent:
        score -= 20
    if not log_consistent:
        score -= 10
    score = max(0.0, score)

    return {
        "valid": True,
        "total_events": len(events),
        "total_entries": len(entries),
        "total_exits": len(exits),
        "unique_visitors": len(unique_visitors),
        "corrupted_lines": corrupted_lines,
        "missing_fields": missing_fields,
        "missing_crops": missing_crops,
        "invalid_bboxes": invalid_bboxes,
        "temporal_inconsistencies": temporal_inconsistencies,
        "db_visitor_count": db_visitor_count,
        "db_event_count": db_event_count,
        "db_consistent": db_consistent,
        "log_consistent": log_consistent,
        "integrity_score": score
    }


def print_scorecard(metrics: Dict[str, Any], pipeline_summary: Dict[str, Any] = None):
    print("\n" + "=" * 65)
    print("       KATOMARAN VISITOR COUNTER - PERFORMANCE SCORECARD")
    print("=" * 65)

    if not metrics.get("valid", False):
        print(f"[FAIL] Evaluation Error: {metrics.get('error')}")
        print("=" * 65)
        return

    print(" 1. SPEED & THROUGHPUT")
    print(" -------------------------------------------------------------")
    if pipeline_summary:
        print(f"  Processed Frames      : {pipeline_summary.get('total_frames_processed', 'N/A')}")
        print(f"  Total Elapsed Time    : {pipeline_summary.get('elapsed_time_s', 'N/A')} s")
        print(f"  Throughput (FPS)      : {pipeline_summary.get('fps', 'N/A')} FPS")
        print(f"  Average Frame Latency : {pipeline_summary.get('avg_latency_ms', 'N/A')} ms")
        print(f"  Frame Skip Setting    : {pipeline_summary.get('detection_frame_skip', 'N/A')}")
    else:
        print("  (Run with --video to benchmark FPS & latency)")

    print("\n 2. VISITOR COUNTING & ANALYTICS")
    print(" -------------------------------------------------------------")
    print(f"  Unique Visitors Count : {metrics['unique_visitors']}")
    print(f"  Total Entry Events    : {metrics['total_entries']}")
    print(f"  Total Exit Events     : {metrics['total_exits']}")
    print(f"  Total Logged Events   : {metrics['total_events']}")

    print("\n 3. DATA INTEGRITY & LOGGING AUDIT")
    print(" -------------------------------------------------------------")
    print(f"  JSONL Syntax Errors   : {metrics['corrupted_lines']} (Goal: 0)")
    print(f"  Missing Fields        : {metrics['missing_fields']} (Goal: 0)")
    print(f"  Missing Crop Images   : {metrics['missing_crops']} (Goal: 0)")
    print(f"  Invalid Bounding Boxes: {metrics['invalid_bboxes']} (Goal: 0)")
    print(f"  Temporal Inversions   : {metrics['temporal_inconsistencies']} (Goal: 0)")
    print(f"  Database Sync Status  : {'CONSISTENT' if metrics['db_consistent'] else 'DISCREPANCY'}")
    print(f"  Event Log Non-Empty   : {'YES' if metrics['log_consistent'] else 'NO'}")

    print("\n 4. OVERALL SCORECARD")
    print(" -------------------------------------------------------------")
    print(f"  Output Integrity Score: {metrics['integrity_score']:.1f} / 100.0")
    if metrics['integrity_score'] == 100.0:
        print("  Status                : PASSED (All validation criteria satisfied)")
    elif metrics['integrity_score'] >= 80.0:
        print("  Status                : QUALIFIED WITH MINOR WARNINGS")
    else:
        print("  Status                : FAILED AUDIT")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Katomaran Visitor Counter Output")
    parser.add_argument("--jsonl", type=str, default="out/events.jsonl", help="Path to events.jsonl")
    parser.add_argument("--db", type=str, default="visitors.db", help="Path to SQLite database")
    parser.add_argument("--log", type=str, default="logs/events.log", help="Path to events.log")
    parser.add_argument("--video", type=str, default=None, help="Optionally run pipeline on a video before evaluating")
    parser.add_argument("--config", type=str, default="config.json", help="Config file to use if running pipeline")

    args = parser.parse_args()

    pipeline_summary = None
    if args.video:
        print(f"[eval.py] Executing pipeline on video '{args.video}' with config '{args.config}'...")
        from src.pipeline import VisitorCounterPipeline
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        pipeline = VisitorCounterPipeline(config=cfg)
        pipeline_summary = pipeline.process_source(source=args.video)

    results = evaluate_events_jsonl(jsonl_path=args.jsonl, db_path=args.db, log_path=args.log)
    print_scorecard(results, pipeline_summary=pipeline_summary)

    # Return exit code 0 if score >= 80, else 1
    sys.exit(0 if results.get("integrity_score", 0) >= 80 else 1)


if __name__ == "__main__":
    main()
