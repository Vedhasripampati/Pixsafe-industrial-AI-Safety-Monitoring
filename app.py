"""PixSafe - AI safety monitoring web app.

Run:  python -m streamlit run app.py
Needs best.pt in the same folder.
"""
import csv
import shutil
import time
from collections import Counter
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PixSafe", page_icon="🦺", layout="wide")

MODEL_PATH = "best.pt"
LOG = Path("violations.csv")
SNAP = Path("snapshots")
COLS = ["time", "type", "image"]
MISSING = {"NO-Hardhat", "NO-Safety Vest"}

st.markdown(
    """
<style>
:root {--y:#FFC400; --ink:#0f172a; --muted:#64748b; --line:rgba(100,116,139,.28);
       --red:#dc2626; --green:#16a34a;}
.block-container {padding-top: 1.6rem; max-width: 1180px;}
#MainMenu, footer {visibility: hidden;}
h1,h2,h3 {letter-spacing: -.01em;}

/* sidebar */
section[data-testid="stSidebar"] {background: linear-gradient(180deg,#0b1220 0%,#111827 100%);}
section[data-testid="stSidebar"] * {color:#e5e7eb;}
section[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,.12);}
section[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.1); border-radius:12px;}
section[data-testid="stSidebar"] [data-testid="stExpander"] details,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary {background: transparent !important;}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary * {color:#f8fafc !important;}
section[data-testid="stSidebar"] [data-baseweb="input"],
section[data-testid="stSidebar"] [data-baseweb="input"] * {background:#1f2937 !important; color:#f8fafc !important;}
section[data-testid="stSidebar"] [data-baseweb="input"] svg {fill:#f8fafc !important;}
section[data-testid="stSidebar"] [data-testid="stNumberInput"] *,
section[data-testid="stSidebar"] input {background:#1f2937 !important; color:#f8fafc !important;
    -webkit-text-fill-color:#f8fafc !important; opacity:1 !important;}
[data-testid="stMetricValue"] {font-size:1.6rem !important;}
[data-testid="stMetricValue"] * {white-space:normal !important; overflow:visible !important;
    text-overflow:clip !important;}
h3 {margin-top:1.2rem !important;}
.brand {display:flex; align-items:center; gap:.6rem; margin:.4rem 0 1rem 0;}
.brand .logo {background:var(--y); color:#111; width:42px; height:42px; border-radius:12px;
              display:flex; align-items:center; justify-content:center; font-size:1.4rem;}
.brand b {font-size:1.35rem; color:#fff;} .brand small {display:block; color:#94a3b8; font-size:.72rem;}

/* hero */
.hero {position:relative; overflow:hidden; color:#fff; margin-bottom:1.4rem;
       background: radial-gradient(circle at 85% 20%, rgba(255,196,0,.32), transparent 45%),
                   linear-gradient(120deg,#0b1220 0%,#1f2937 60%,#7c2d12 100%);
       padding: 2.6rem 2.6rem 2.2rem; border-radius: 22px;
       border:1px solid rgba(255,255,255,.08); box-shadow:0 18px 40px -18px rgba(0,0,0,.55);}
.hero:after {content:""; position:absolute; right:-40px; top:0; bottom:0; width:260px; opacity:.22;
       background: repeating-linear-gradient(135deg,#FFC400 0 18px,transparent 18px 36px);}
.hero h1 {color:#fff; font-size:3.1rem; margin:.7rem 0 .4rem 0; line-height:1.05;}
.hero h1 span {color:var(--y);}
.hero p {color:#cbd5e1; font-size:1.1rem; margin:0; max-width:680px; position:relative; z-index:1;}
.pill {display:inline-block; padding:.2rem .85rem; border-radius:999px;
       background:var(--y); color:#111; font-weight:800; font-size:.75rem; letter-spacing:.06em;}
.chips {margin-top:1.2rem; position:relative; z-index:1;}
.chip {display:inline-block; margin:0 .4rem .4rem 0; padding:.3rem .8rem; border-radius:999px;
       background:rgba(255,255,255,.1); border:1px solid rgba(255,255,255,.18);
       color:#f1f5f9; font-size:.85rem;}

/* page title */
.ptitle {display:flex; align-items:center; gap:.8rem; margin:.2rem 0 1.2rem 0;
         padding-bottom:.9rem; border-bottom:3px solid var(--y);}
.ptitle .ic {font-size:1.8rem;}
.ptitle h2 {margin:0; font-size:1.9rem;} .ptitle p {margin:0; color:var(--muted);}

/* cards */
.card {border:1px solid var(--line); border-radius:16px; padding:1.2rem 1.25rem; height:100%;
       background: rgba(148,163,184,.07); transition: transform .15s, box-shadow .15s;}
.card:hover {transform: translateY(-3px); box-shadow:0 12px 26px -14px rgba(0,0,0,.45);
             border-color: var(--y);}
.card h4 {margin:.3rem 0 .35rem 0;} .card p {margin:0; opacity:.82; font-size:.95rem;}
.card .ico {font-size:1.7rem;}
.step {display:inline-flex; width:30px; height:30px; border-radius:50%; align-items:center;
       justify-content:center; background:var(--y); color:#111; font-weight:800; font-size:.9rem;}

/* stats */
.stat {border-radius:16px; padding:1.1rem 1.3rem; background:#111827; color:#fff;
       border-left:6px solid var(--y);}
.stat .v {font-size:2rem; font-weight:800; color:var(--y); line-height:1.1;}
.stat .l {color:#cbd5e1; font-size:.85rem;}

/* status */
.status {border-radius:14px; padding:1rem 1.1rem; font-weight:700; font-size:1.05rem;}
.status.ok {background:rgba(22,163,74,.14); color:#15803d; border:1px solid rgba(22,163,74,.4);}
.status.bad {background:rgba(220,38,38,.14); color:#b91c1c; border:1px solid rgba(220,38,38,.5);
             animation: blink 1s infinite;}
.status.idle {background:rgba(100,116,139,.14); color:#475569; border:1px solid var(--line);}
@keyframes blink {50% {box-shadow:0 0 0 6px rgba(220,38,38,.18);}}
.legend span {display:inline-block; margin:.1rem .5rem .1rem 0; font-size:.82rem; color:var(--muted);}
.dot {display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px;}

/* widgets */
[data-testid="stMetric"] {background:rgba(148,163,184,.08); border:1px solid var(--line);
       border-radius:14px; padding:.8rem 1rem;}
[data-testid="stMetricValue"] {color:#b45309;}
[data-testid="stFileUploader"] section {border:2px dashed var(--y); border-radius:16px;
       background:rgba(255,196,0,.06);}
div.stButton > button, div.stDownloadButton > button {background:var(--y); color:#111;
       border:0; border-radius:10px; font-weight:700;}
div.stButton > button:hover, div.stDownloadButton > button:hover {background:#ffd633; color:#000;}
[data-testid="stImage"] img {border-radius:14px;}
.foot {text-align:center; color:var(--muted); font-size:.82rem; margin-top:2.5rem;
       padding-top:1rem; border-top:1px solid var(--line);}
</style>
""",
    unsafe_allow_html=True,
)


def title(icon, text, sub=""):
    st.markdown(
        f'<div class="ptitle"><div class="ic">{icon}</div><div><h2>{text}</h2>'
        f"<p>{sub}</p></div></div>",
        unsafe_allow_html=True,
    )


def footer():
    st.markdown(
        '<div class="foot">PixSafe · AI Safety Monitoring for Industrial Sites · '
        "Hexart project · Built with YOLO11, OpenCV and Streamlit</div>",
        unsafe_allow_html=True,
    )


def status(kind, text):
    return f'<div class="status {kind}">{text}</div>'


# ---------- helpers ----------
@st.cache_resource
def load_model():
    from ultralytics import YOLO

    return YOLO(MODEL_PATH)


def model_ready():
    if not Path(MODEL_PATH).exists():
        st.error("best.pt not found. Put it in the same folder as app.py.")
        return None
    return load_model()


def ensure_log():
    if not LOG.exists() or LOG.stat().st_size == 0:
        LOG.write_text("time,type,image\n")


def save_violation(image_bgr, kind):
    import cv2

    SNAP.mkdir(exist_ok=True)
    ensure_log()
    stamp = datetime.now()
    path = f"snapshots/{stamp:%Y%m%d_%H%M%S}_{kind.replace(' ', '_')}.jpg"
    cv2.imwrite(path, image_bgr)
    with LOG.open("a", newline="") as f:
        csv.writer(f).writerow([f"{stamp:%Y-%m-%d %H:%M:%S}", kind, path])


def load_records():
    try:
        df = pd.read_csv(LOG)
        if "type" not in df.columns:  # file written without a header line
            df = pd.read_csv(LOG, header=None, names=COLS)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        df = pd.DataFrame(columns=COLS)
    return df


# ---------- sidebar ----------
st.sidebar.markdown('<div class="brand"><div class="logo">🦺</div><div><b>PixSafe</b><small>AI safety monitoring</small></div></div>', unsafe_allow_html=True)
page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "🎥 Live Detection", "📷 Upload Photo", "📊 Dashboard", "ℹ️ About"],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.subheader("Settings")
conf = st.sidebar.slider("Detection confidence", 0.2, 0.9, 0.5, 0.05)
with st.sidebar.expander("Camera and danger zone"):
    cam = st.number_input("Camera number", 0, 5, 0)
    zx1 = st.slider("Zone left", 0, 1280, 300)
    zy1 = st.slider("Zone top", 0, 720, 100)
    zx2 = st.slider("Zone right", 0, 1280, 640)
    zy2 = st.slider("Zone bottom", 0, 720, 500)
    hold = st.slider("Seconds before alert", 1, 5, 2)
    cooldown = st.slider("Seconds between saved records", 5, 120, 30)


# ---------- pages ----------
def home_page():
    st.markdown(
        """
<div class="hero">
  <span class="pill">AI SAFETY MONITORING</span>
  <h1>Pix<span>Safe</span></h1>
  <p>A camera and AI system that spots missing helmets, missing vests and
  danger-zone entry, alerts the supervisor and keeps a record.</p>
  <div class="chips">
    <span class="chip">⛑️ Helmet check</span><span class="chip">🦺 Vest check</span>
    <span class="chip">🚧 Danger zone</span><span class="chip">🔔 Instant alert</span>
    <span class="chip">🗂️ Auto record</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    n = len(load_records())
    stats = [(str(n), "Violations recorded"), ("5", "Classes detected"),
             ("0.62", "Test mAP50"), ("YOLO11", "AI model")]
    for col, (v, l) in zip(st.columns(4), stats):
        col.markdown(f'<div class="stat"><div class="v">{v}</div><div class="l">{l}</div></div>',
                     unsafe_allow_html=True)

    st.markdown("### How it works")
    steps = [
        ("1", "📹", "Camera", "A webcam or video watches the work area."),
        ("2", "🧠", "AI detects", "A YOLO11 model finds people, helmets and vests."),
        ("3", "📏", "Rules check", "Missing PPE or entering the yellow zone is flagged."),
        ("4", "🔔", "Alert and record", "Photo, time and type are saved to the dashboard."),
    ]
    for col, (n_, ico, t, text) in zip(st.columns(4), steps):
        col.markdown(
            f'<div class="card"><span class="step">{n_}</span> <span class="ico">{ico}</span>'
            f"<h4>{t}</h4><p>{text}</p></div>",
            unsafe_allow_html=True,
        )

    st.markdown("### Try it")
    tries = [
        ("🎥", "Live Detection", "Use your webcam. Stand in the yellow box to trigger an alert."),
        ("📷", "Upload Photo", "Check any site photo for missing helmets and vests."),
        ("📊", "Dashboard", "See every saved violation with its photo and time."),
    ]
    for col, (ico, t, text) in zip(st.columns(3), tries):
        col.markdown(
            f'<div class="card"><span class="ico">{ico}</span><h4>{t}</h4><p>{text}</p></div>',
            unsafe_allow_html=True,
        )
    st.caption("Use the menu on the left to open each page.")
    footer()


def live_page():
    title("🎥", "Live detection", "The yellow box is the danger zone. Change it in the sidebar settings.")
    left, right = st.columns([3, 1.2])
    with left:
        source = st.radio("Source", ["Webcam", "Video file"], horizontal=True)
        vfile = None
        if source == "Video file":
            vfile = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
        run = st.toggle("Start detection", key="cam_on")
        video = st.empty()
    with right:
        st.markdown("#### Status")
        alert_box = st.empty()
        stats_box = st.empty()
        st.markdown(
            '<div class="legend"><span><i class="dot" style="background:#16a34a"></i>Helmet / Vest</span>'
            '<span><i class="dot" style="background:#dc2626"></i>Missing PPE</span>'
            '<span><i class="dot" style="background:#FFC400"></i>Danger zone</span></div>',
            unsafe_allow_html=True,
        )

    if not run:
        video.info("Turn on **Start detection** to begin.")
        alert_box.markdown(status("idle", "⏸ Idle"), unsafe_allow_html=True)
        return

    model = model_ready()
    if model is None:
        return
    import cv2

    if source == "Video file":
        if vfile is None:
            st.warning("Upload a video first.")
            return
        import tempfile

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(vfile.name).suffix)
        tmp.write(vfile.read())
        tmp.close()
        cap = cv2.VideoCapture(tmp.name)
    else:
        cap = cv2.VideoCapture(int(cam), cv2.CAP_DSHOW)
    if not cap.isOpened():
        st.error("Cannot open the camera or video. Close other apps using the camera, or change the camera number.")
        return

    first_seen, last_saved = {}, {}
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                st.info("Finished: no more frames from the source.")
                break
            result = model(frame, conf=conf, verbose=False)[0]
            view = result.plot()
            found, counts = set(), Counter()
            for box in result.boxes:
                name = model.names[int(box.cls)]
                counts[name] += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if name in MISSING:
                    found.add(name)
                if name == "Person":
                    foot_x = (x1 + x2) // 2
                    if zx1 <= foot_x <= zx2 and zy1 <= y2 <= zy2:
                        found.add("Danger zone entry")
            cv2.rectangle(view, (zx1, zy1), (zx2, zy2), (0, 255, 255), 2)

            now = time.time()
            first_seen = {k: first_seen.get(k, now) for k in found}
            active = [k for k in sorted(found) if now - first_seen[k] >= hold]
            for i, kind in enumerate(active):
                cv2.putText(view, f"ALERT: {kind}", (20, 40 + 35 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                if now - last_saved.get(kind, 0) >= cooldown:
                    save_violation(view, kind)
                    last_saved[kind] = now

            video.image(view[:, :, ::-1], channels="RGB")
            if active:
                alert_box.markdown(status("bad", "<br>".join(f"🚨 {k}" for k in active)), unsafe_allow_html=True)
            else:
                alert_box.markdown(status("ok", "✅ All clear"), unsafe_allow_html=True)
            stats_box.markdown(
                f"👷 People: **{counts.get('Person', 0)}**  \n"
                f"⛑️ Helmets: **{counts.get('Hardhat', 0)}**  \n"
                f"🦺 Vests: **{counts.get('Safety Vest', 0)}**"
            )
    finally:
        cap.release()


def upload_page():
    title("📷", "Check photos", "Upload one or more site photos. PixSafe marks people, helmets and vests.")
    model = model_ready()
    if model is None:
        return
    files = st.file_uploader("Choose photos", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True)
    if not files:
        st.info("For best results use a clear photo where workers are close to the camera.")
        return
    from PIL import Image

    tabs = st.tabs([f"{i + 1}. {f.name[:18]}" for i, f in enumerate(files)])
    for tab, file in zip(tabs, files):
        with tab:
            rgb = np.array(Image.open(file).convert("RGB"))
            result = model(rgb[:, :, ::-1], conf=conf, verbose=False)[0]
            annotated = result.plot()[:, :, ::-1]
            counts = Counter(model.names[int(c)] for c in result.boxes.cls)
            people = counts.get("Person", 0)
            bad = counts.get("NO-Hardhat", 0) + counts.get("NO-Safety Vest", 0)
            good = counts.get("Hardhat", 0) + counts.get("Safety Vest", 0)
            total = good + bad
            score = round(100 * good / total) if total else None

            left, right = st.columns([2, 1])
            left.image(annotated, caption="Detections")
            with right:
                st.subheader("Result")
                if "NO-Hardhat" in counts:
                    st.error("ALERT: worker without a helmet")
                if "NO-Safety Vest" in counts:
                    st.error("ALERT: worker without a safety vest")
                if not set(counts) & MISSING:
                    st.success("No missing PPE detected")
                if "Safety Vest" in counts and "NO-Safety Vest" in counts:
                    st.warning("Vest results are mixed. Please check the photo manually.")
                if "Hardhat" in counts and "NO-Hardhat" in counts:
                    st.warning("Helmet results are mixed. Please check the photo manually.")
                if score is not None:
                    st.metric("PPE compliance", f"{score}%")
                    st.progress(score / 100)
                st.write(f"👷 People: **{people}**")
                st.write(f"⛑️ Helmets: **{counts.get('Hardhat', 0)}**")
                st.write(f"🦺 Vests: **{counts.get('Safety Vest', 0)}**")
                if bad and st.button("Save as violation", key=f"sv_{file.name}_{id(file)}"):
                    save_violation(annotated[:, :, ::-1], "Photo check: missing PPE")
                    st.toast("Saved to the dashboard")
                buf = BytesIO()
                Image.fromarray(annotated).save(buf, format="PNG")
                st.download_button("Download result image", buf.getvalue(),
                                   f"pixsafe_{file.name}.png", "image/png",
                                   key=f"dl_{file.name}_{id(file)}")
    footer()


def dashboard_page():
    title("📊", "Violation dashboard", "Every alert saved by the live camera, with photo and time.")
    top = st.columns([1, 6])
    if top[0].button("Refresh"):
        st.rerun()
    df = load_records()
    if df.empty:
        st.info("No violations recorded yet. Start the camera on the Live Detection page.")
        footer()
        return
    df["time"] = pd.to_datetime(df["time"], errors="coerce")

    kinds = sorted(df["type"].unique())
    chosen = st.multiselect("Filter by type", kinds, default=kinds)
    view = df[df["type"].isin(chosen)] if chosen else df

    risk = {"Danger zone entry": 3, "NO-Hardhat": 2, "NO-Safety Vest": 1}
    score = int(sum(risk.get(t, 1) for t in view["type"]))
    last = view["time"].max()
    c = st.columns(4)
    c[0].metric("Total violations", len(view))
    c[1].metric("Most common", view["type"].mode().iat[0] if len(view) else "-")
    c[2].metric("Risk points", score, help="Danger zone = 3, no helmet = 2, no vest = 1")
    c[3].metric("Last alert", last.strftime("%H:%M:%S") if pd.notna(last) else "-")

    c1, c2 = st.columns([1, 1.4])
    c1.subheader("By type")
    c1.bar_chart(view["type"].value_counts())
    c2.subheader("Alerts over time")
    if len(view):
        c2.line_chart(view.set_index("time").resample("1min").size().rename("alerts"))
    else:
        c2.info("Nothing to show.")

    st.subheader("Recent records")
    st.dataframe(view.iloc[::-1], hide_index=True, height=260)
    st.download_button("Download records (CSV)", view.to_csv(index=False).encode(),
                       "pixsafe_violations.csv", "text/csv")

    st.subheader("Latest snapshots")
    cols = st.columns(3)
    for i, row in enumerate(view.tail(6).iloc[::-1].itertuples()):
        if Path(row.image).exists():
            cols[i % 3].image(row.image, caption=f"{row.time:%H:%M:%S} - {row.type}")

    with st.expander("Reset demo data"):
        sure = st.checkbox("I understand this deletes all records and photos")
        if st.button("Clear all records", disabled=not sure):
            shutil.rmtree(SNAP, ignore_errors=True)
            LOG.unlink(missing_ok=True)
            st.rerun()
    footer()


def about_page():
    title("ℹ️", "About PixSafe", "The problem, the solution, honest results and limits.")
    st.subheader("The problem")
    st.write(
        "On construction sites and in small factories, some workers skip helmets or vests "
        "or enter danger zones, and one supervisor cannot watch everyone all the time. "
        "India's registered factories reported an average of 1,109 deaths a year between "
        "2017 and 2020 (DGFASLI data reported by IndiaSpend). Experts say the real numbers "
        "are higher because of under-reporting. These figures cover all accident causes, "
        "not only missing protective equipment."
    )
    st.subheader("Our solution")
    st.write(
        "PixSafe uses a camera and a fine-tuned YOLO11 model to detect people, helmets and "
        "vests, checks simple safety rules, and saves a photo, time and type for every "
        "alert. It supports a safety officer and does not replace one."
    )
    st.subheader("Model results (60 unseen test images)")
    scores = pd.DataFrame(
        {
            "Class": ["All classes", "Hardhat", "NO-Hardhat", "Safety Vest", "NO-Safety Vest", "Person"],
            "Precision": [0.734, 0.957, 0.598, 0.614, 0.799, 0.701],
            "Recall": [0.573, 0.655, 0.472, 0.652, 0.467, 0.621],
            "mAP50": [0.619, 0.782, 0.386, 0.674, 0.580, 0.674],
        }
    )
    st.dataframe(scores, hide_index=True)
    st.subheader("Known limitations")
    st.markdown(
        "- Works best when workers are close and clearly visible\n"
        "- Distant or small people are often missed\n"
        "- Hanging gear or unusual objects can cause false alerts\n"
        "- When unsure, the model can give mixed labels for one person\n"
        "- A human supervisor must confirm every alert"
    )
    st.subheader("Privacy")
    st.write("PixSafe detects equipment and position only. It does not recognise faces or identify workers.")
    st.subheader("Technology and credits")
    st.write(
        "Python, Ultralytics YOLO11, OpenCV, Streamlit and pandas. Trained on the "
        "Construction Site Safety dataset by AAF11 (Roboflow Universe, CC BY 4.0)."
    )
    st.subheader("Future scope")
    st.write(
        "More training images (caps, empty gear, distance, crowds), a larger model, "
        "SMS or WhatsApp alerts, fire and smoke detection, and fall detection."
    )
    footer()


page = page.split(" ", 1)[1]
if page == "Home":
    home_page()
elif page == "Live Detection":
    live_page()
elif page == "Upload Photo":
    upload_page()
elif page == "Dashboard":
    dashboard_page()
else:
    about_page()