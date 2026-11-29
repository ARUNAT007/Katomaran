import os
import json
import sqlite3
import time
import cv2
import pandas as pd
import streamlit as st
from PIL import Image

from eval import evaluate_events_jsonl
from src.pipeline import VisitorCounterPipeline
from src.utils import draw_visitor_overlay

st.set_page_config(
    page_title="Katomaran Visitor Counter | Live Analytics Dashboard",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern dashboard styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .status-badge {
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .status-pass {
        background-color: #DEF7EC;
        color: #03543F;
    }
</style>
""", unsafe_allow_html=True)

st.sidebar.image("https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg", width=80)
st.sidebar.title("Katomaran Challenge")
st.sidebar.markdown("**AI & Video Analytics Hackathon**")

app_mode = st.sidebar.radio(
    "Navigation",
    ["📊 Real-Time Video Processing", "👥 Visitor Gallery & Database", "📜 Event Logs (JSONL)", "🎯 Performance Scorecard", "⚙️ Pipeline Settings"]
)

@st.cache_data
def load_config():
    with open("config.json", "r", encoding="utf-8") as f:
        return json.load(f)

config = load_config()

# -------------------------------------------------------------------------------------
# MODE 1: Real-Time Video Processing
# -------------------------------------------------------------------------------------
if app_mode == "📊 Real-Time Video Processing":
    st.markdown('<div class="main-header">Real-Time Visitor Counter & Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">CPU-Optimized YOLO Face Detection & ArcFace Re-Identification Pipeline</div>', unsafe_allow_html=True)

    col_ctrl, col_stats = st.columns([1, 2])
    with col_ctrl:
        source_type = st.selectbox("Video Source", ["Sample Video (data/sample_video.mp4)", "Upload MP4 Video", "RTSP / Camera Stream"])
        
        video_path = "data/sample_video.mp4"
        if source_type == "Upload MP4 Video":
            uploaded = st.file_uploader("Upload video file", type=["mp4", "avi", "mov"])
            if uploaded:
                video_path = f"data/{uploaded.name}"
                with open(video_path, "wb") as f:
                    f.write(uploaded.getbuffer())
        elif source_type == "RTSP / Camera Stream":
            rtsp_url = st.text_input("Stream URL / Camera Index", "0")
            video_path = rtsp_url

        col_b1, col_b2 = st.columns(2)
        start_btn = col_b1.button("▶️ Start Processing", type="primary", use_container_width=True)
        reset_btn = col_b2.button("🧹 Clean Logs", use_container_width=True)

        if reset_btn:
            for f in ["out/events.jsonl", "logs/events.log", "visitors.db", "visitors.db-wal", "visitors.db-shm"]:
                if os.path.exists(f):
                    try:
                        os.remove(f)
                    except Exception:
                        pass
            st.success("Cleaned database and event logs.")

    # Top KPI Metrics Display
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    metric_fps = kpi1.metric("Live Throughput", "0.0 FPS")
    metric_visitors = kpi2.metric("Total Visitors", "0")
    metric_active = kpi3.metric("Active in Frame", "0")
    metric_events = kpi4.metric("Logged Events", "0")

    video_placeholder = st.empty()
    status_placeholder = st.empty()

    if start_btn:
        if not os.path.exists(video_path) and not video_path.isdigit() and not video_path.startswith("rtsp"):
            st.error(f"File not found: {video_path}")
        else:
            status_placeholder.info(f"Initializing pipeline with {config['models']['detector_backend'].upper()} backend on CPU...")
            pipeline = VisitorCounterPipeline(config=config)

            cap_source = int(video_path) if video_path.isdigit() else video_path
            cap = cv2.VideoCapture(cap_source)
            fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0

            frame_idx = 0
            start_wall = time.perf_counter()
            processed = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1
                video_time_s = frame_idx / fps_in

                should_detect = (frame_idx % (pipeline.detection_frame_skip + 1) == 0) or (frame_idx == 1)
                if should_detect:
                    detections = pipeline.detector.detect(frame)
                    last_detections = detections
                else:
                    detections = last_detections

                pipeline.tracker.update(detections, frame, video_time_s)
                processed += 1

                elapsed = time.perf_counter() - start_wall
                cur_fps = processed / max(elapsed, 1e-5)

                vis_frame = draw_visitor_overlay(
                    frame=frame,
                    active_tracks={t.track_id: {"bbox": t.bbox} for t in pipeline.tracker.active_tracks.values()},
                    fps=cur_fps,
                    unique_visitors_count=pipeline.tracker.next_face_id - 1,
                    frame_idx=frame_idx,
                    video_time_s=video_time_s
                )

                if frame_idx % 2 == 0:
                    vis_rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(vis_rgb, channels="RGB", use_container_width=True)

                    metric_fps.metric("Live Throughput", f"{cur_fps:.1f} FPS")
                    metric_visitors.metric("Total Visitors", str(pipeline.tracker.next_face_id - 1))
                    metric_active.metric("Active in Frame", str(len(pipeline.tracker.active_tracks)))

            cap.release()
            final_time_s = frame_idx / fps_in
            pipeline.tracker.flush_all_exits(final_time_s)
            pipeline.logger.close()
            pipeline.database.close()

            status_placeholder.success(f"Processing Complete! Processed {processed} frames at an average of {cur_fps:.1f} FPS.")

# -------------------------------------------------------------------------------------
# MODE 2: Visitor Gallery & Database
# -------------------------------------------------------------------------------------
elif app_mode == "👥 Visitor Gallery & Database":
    st.markdown('<div class="main-header">Registered Visitor Gallery</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Persistent SQLite Database Records with Face Crops and Timestamps</div>', unsafe_allow_html=True)

    if not os.path.exists("visitors.db"):
        st.warning("Database visitors.db not found. Run the pipeline first.")
    else:
        conn = sqlite3.connect("visitors.db")
        c = conn.cursor()
        rows = c.execute("SELECT face_id, first_seen_time, last_seen_time, total_visits, entry_crop_path, exit_crop_path, created_at FROM visitors ORDER BY face_id ASC").fetchall()
        conn.close()

        if not rows:
            st.info("No visitors registered in the database yet.")
        else:
            st.write(f"Total Unique Visitors Registered: **{len(rows)}**")

            cols = st.columns(3)
            for idx, r in enumerate(rows):
                fid, f_seen, l_seen, visits, entry_crop, exit_crop, created = r
                col = cols[idx % 3]
                with col:
                    with st.container(border=True):
                        st.subheader(f"Visitor ID: #{fid}")
                        st.caption(f"First Seen: {f_seen:.2f}s | Last Seen: {l_seen:.2f}s | Visits: {visits}")
                        
                        img_col1, img_col2 = st.columns(2)
                        with img_col1:
                            st.caption("Entry Crop")
                            if entry_crop and os.path.exists(entry_crop):
                                st.image(entry_crop, use_container_width=True)
                            else:
                                st.text("No entry crop")
                        with img_col2:
                            st.caption("Exit Crop")
                            if exit_crop and os.path.exists(exit_crop):
                                st.image(exit_crop, use_container_width=True)
                            else:
                                st.text("No exit crop")

# -------------------------------------------------------------------------------------
# MODE 3: Event Logs (JSONL)
# -------------------------------------------------------------------------------------
elif app_mode == "📜 Event Logs (JSONL)":
    st.markdown('<div class="main-header">Event Logs & Audit Trail</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Validating out/events.jsonl (Hackathon Required Format)</div>', unsafe_allow_html=True)

    jsonl_path = "out/events.jsonl"
    if not os.path.exists(jsonl_path):
        st.warning(f"File {jsonl_path} does not exist yet. Run the pipeline to generate events.")
    else:
        records = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except Exception:
                        pass

        if records:
            df = pd.DataFrame(records)
            st.dataframe(df, use_container_width=True)

            st.download_button(
                "📥 Download events.jsonl",
                data=open(jsonl_path, "r", encoding="utf-8").read(),
                file_name="events.jsonl",
                mime="application/jsonlines"
            )
        else:
            st.info("events.jsonl is currently empty.")

# -------------------------------------------------------------------------------------
# MODE 4: Performance Scorecard
# -------------------------------------------------------------------------------------
elif app_mode == "🎯 Performance Scorecard":
    st.markdown('<div class="main-header">Performance Scorecard & Validation</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Automated Integrity and Benchmark Auditing (eval.py)</div>', unsafe_allow_html=True)

    if st.button("🔄 Run Scorecard Evaluation Now", type="primary"):
        metrics = evaluate_events_jsonl()
        if not metrics.get("valid"):
            st.error(f"Scorecard Failed: {metrics.get('error')}")
        else:
            score = metrics.get("integrity_score", 0.0)
            st.metric("Total Scorecard Integrity Score", f"{score:.1f} / 100.0")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Unique Visitors", metrics["unique_visitors"])
            c2.metric("Total Entries", metrics["total_entries"])
            c3.metric("Total Exits", metrics["total_exits"])
            c4.metric("Logged Events", metrics["total_events"])

            st.markdown("### Audit Checklist")
            st.markdown(f"- ✅ **JSONL Syntax Errors**: {metrics['corrupted_lines']}")
            st.markdown(f"- ✅ **Missing Fields**: {metrics['missing_fields']}")
            st.markdown(f"- ✅ **Missing Crop Files**: {metrics['missing_crops']}")
            st.markdown(f"- ✅ **Invalid Bounding Boxes**: {metrics['invalid_bboxes']}")
            st.markdown(f"- ✅ **Database Consistency**: {'PASS (Consistent)' if metrics['db_consistent'] else 'FAIL'}")
            st.markdown(f"- ✅ **Human-Readable Log**: {'PASS (Present)' if metrics['log_consistent'] else 'FAIL'}")

            if os.path.exists("RESULTS.md"):
                st.markdown("---")
                st.markdown("### RESULTS.md Benchmark Summary")
                st.markdown(open("RESULTS.md", "r", encoding="utf-8").read())

# -------------------------------------------------------------------------------------
# MODE 5: Pipeline Settings
# -------------------------------------------------------------------------------------
elif app_mode == "⚙️ Pipeline Settings":
    st.markdown('<div class="main-header">Pipeline Configuration Editor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Adjust settings in config.json</div>', unsafe_allow_html=True)

    with st.form("settings_form"):
        frame_skip = st.slider("detection_frame_skip (Frames skipped between YOLO runs)", 0, 10, config.get("detection_frame_skip", 3))
        backend = st.selectbox("YOLO Detector Backend", ["onnx", "pytorch"], index=0 if config["models"]["detector_backend"] == "onnx" else 1)
        conf_thresh = st.slider("Face Detection Confidence Threshold", 0.1, 0.9, float(config["models"]["conf_threshold"]))
        sim_thresh = st.slider("ArcFace Re-ID Cosine Similarity Threshold", 0.1, 0.9, float(config["tracker"]["similarity_threshold"]))
        async_io = st.checkbox("Asynchronous Crop Image Saving", value=config["logging"]["async_image_save"])

        submit = st.form_submit_button("💾 Save Settings to config.json")
        if submit:
            config["detection_frame_skip"] = frame_skip
            config["models"]["detector_backend"] = backend
            config["models"]["conf_threshold"] = conf_thresh
            config["tracker"]["similarity_threshold"] = sim_thresh
            config["logging"]["async_image_save"] = async_io
            with open("config.json", "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2)
            st.success("Updated config.json successfully!")
