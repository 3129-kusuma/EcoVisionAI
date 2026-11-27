import json
from pathlib import Path
from datetime import datetime
import csv

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

# ============================================================
# EcoVision AI — polished multi-page waste intelligence app
# Model: EfficientNetB0 transfer-learning classifier
# ============================================================

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "ecovision_waste_classifier.keras"
CLASSES_PATH = BASE_DIR / "models" / "class_names.json"
DATA_DIR = BASE_DIR / "data"
HISTORY_PATH = DATA_DIR / "prediction_history.csv"
IMAGE_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 55.0

st.set_page_config(
    page_title="EcoVision AI | Smart Waste Intelligence",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --eco:#13A879; --eco2:#0B7658; --ink:#10231D; --muted:#64756F; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:linear-gradient(145deg,#F4FBF7 0%,#F7FAF8 48%,#EAF6F0 100%); color:var(--ink); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0B2B22 0%,#123D30 100%); }
[data-testid="stSidebar"] * { color:#F0FFF7 !important; }
.block-container { padding-top:1.7rem; padding-bottom:3rem; max-width:1400px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:#102D23; }
.hero {
 background:linear-gradient(115deg,#0B382A 0%,#087B58 58%,#19A879 100%);
 padding:30px 34px; border-radius:24px; color:white; margin-bottom:22px;
 box-shadow:0 14px 35px rgba(9,91,63,.18);
}
.hero h1 { color:white !important; font-size:2.35rem !important; margin:0 0 8px 0; }
.hero p { color:#DDF9EA; font-size:1.02rem; margin:0; }
.eyebrow { color:#A7F3CF; font-size:.76rem; letter-spacing:2px; font-weight:700; text-transform:uppercase; }
.metric-card {
 background:white; border:1px solid #DCEDE4; border-radius:18px;
 padding:18px 20px; box-shadow:0 6px 18px rgba(19,74,52,.055); min-height:112px;
}
.metric-label { color:#688078; font-size:.82rem; font-weight:600; }
.metric-value { color:#123D2D; font-family:'Space Grotesk'; font-size:1.85rem; font-weight:700; margin-top:5px; }
.metric-note { color:#81948C; font-size:.75rem; margin-top:3px; }
.panel { background:#FFFFFF; border:1px solid #DDEDE5; border-radius:20px; padding:20px; box-shadow:0 7px 22px rgba(19,74,52,.045); }
.pill { display:inline-block; padding:6px 11px; border-radius:999px; background:#E2F8ED; color:#08734F; font-size:.78rem; font-weight:700; }
.tip { background:#E9F8EF; border-left:4px solid #13A879; border-radius:10px; padding:13px 16px; color:#234B3A; }
.small-muted { color:#72877E; font-size:.82rem; }
div.stButton > button[kind="primary"] { background:linear-gradient(90deg,#087B58,#15A879); border:0; border-radius:12px; color:white; font-weight:700; padding:.62rem 1.2rem; }
div.stButton > button { border-radius:11px; }
[data-testid="stFileUploader"] { background:white; border:1px dashed #9CCDB4; border-radius:16px; padding:10px; }
hr { border-color:#DCEBE2; }
</style>
""", unsafe_allow_html=True)

# ---------- Data and model helpers ----------
GUIDANCE = {
    "cardboard": {
        "emoji":"📦", "title":"Cardboard", "stream":"Dry paper & cardboard recycling",
        "action":"Flatten clean, dry cardboard and place it in your local paper/cardboard collection.",
        "reuse":"Reuse sturdy boxes for storage, packing, moving, or school craft projects.",
        "avoid":"Keep it away from moisture, oil, and food contamination."
    },
    "glass": {
        "emoji":"🍾", "title":"Glass", "stream":"Glass collection / recycling point",
        "action":"Separate glass and follow your local collection rules. Wrap broken glass securely and label it before disposal.",
        "reuse":"Intact, clean jars and bottles may be reused for storage where food-safety rules allow.",
        "avoid":"Do not handle broken glass with bare hands; some ceramics and mirrors are not accepted with bottle glass."
    },
    "metal": {
        "emoji":"🥫", "title":"Metal", "stream":"Metal recycling collection",
        "action":"Empty containers and send accepted metal items to a local scrap or recycling collection point.",
        "reuse":"Clean, safe tins can be repurposed for desk storage or planters after removing sharp edges.",
        "avoid":"Do not reuse containers that held chemicals, oils, or unknown substances."
    },
    "paper": {
        "emoji":"📄", "title":"Paper", "stream":"Paper recycling",
        "action":"Keep paper clean and dry, then place it in the paper recycling stream.",
        "reuse":"Use blank sides for notes, rough work, lists, or craft activities.",
        "avoid":"Greasy, wet, laminated, or heavily food-soiled paper may not be recyclable."
    },
    "plastic": {
        "emoji":"🧴", "title":"Plastic", "stream":"Accepted plastic recycling stream",
        "action":"Check the resin code and local rules. Empty and rinse containers if required by your collection service.",
        "reuse":"Reuse clean containers only for suitable non-food storage or other safe purposes.",
        "avoid":"Do not heat or reuse unknown plastics for food or drinking water."
    },
    "trash": {
        "emoji":"🗑️", "title":"General waste", "stream":"Check local waste guidance",
        "action":"This dataset category groups miscellaneous waste. Inspect the item and check local rules for the correct stream.",
        "reuse":"Reuse only if the item is clean, intact, and safe for its intended purpose.",
        "avoid":"Do not place batteries, e-waste, chemicals, medical waste, or sharp objects in ordinary mixed waste."
    }
}

def normalize_classes(raw):
    if isinstance(raw, dict):
        try:
            return [str(v) for k, v in sorted(raw.items(), key=lambda x: int(x[0]))]
        except Exception:
            return [str(v) for v in raw.values()]
    if isinstance(raw, list):
        return [str(x) for x in raw]
    raise ValueError("class_names.json must contain a list or dictionary.")

@st.cache_resource(show_spinner="Loading EcoVision AI model...")
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_class_names():
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        return normalize_classes(json.load(f))

def read_history():
    if HISTORY_PATH.exists():
        try:
            return pd.read_csv(HISTORY_PATH)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame(columns=[
        "timestamp","predicted_class","confidence","source","filename"
    ])

def save_prediction(label, confidence, source, filename):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "predicted_class": label,
        "confidence": round(float(confidence), 2),
        "source": source,
        "filename": filename or "camera_capture",
    }
    exists = HISTORY_PATH.exists()
    with open(HISTORY_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not exists:
            writer.writeheader()
        writer.writerow(row)

def predict_image(model, class_names, image):
    img = image.convert("RGB").resize(IMAGE_SIZE)
    arr = np.asarray(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    scores = model.predict(arr, verbose=0)[0]
    # The training notebook uses a softmax output.
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or len(scores) != len(class_names):
        raise ValueError(
            f"Model returned {len(scores)} scores but class_names.json contains "
            f"{len(class_names)} classes. Check that both files come from the same training run."
        )
    order = np.argsort(scores)[::-1]
    top_idx = int(order[0])
    return class_names[top_idx], float(scores[top_idx]) * 100, [
        (class_names[int(i)], float(scores[int(i)]) * 100) for i in order[:min(3, len(order))]
    ]

def hero(kicker, title, subtitle):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{kicker}</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True
    )

def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True
    )

def require_model():
    missing = []
    if not MODEL_PATH.exists(): missing.append(str(MODEL_PATH))
    if not CLASSES_PATH.exists(): missing.append(str(CLASSES_PATH))
    if missing:
        st.error("Required model files are missing:\n\n" + "\n".join(f"- `{x}`" for x in missing))
        st.info("Place both downloaded Colab files inside the project's `models` folder.")
        st.stop()
    try:
        return load_model(), load_class_names()
    except Exception as e:
        st.error(f"Could not load the model: {e}")
        st.stop()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## ♻️ EcoVision AI")
    st.caption("SMART WASTE INTELLIGENCE")
    st.markdown("---")
    page = st.radio(
        "WORKSPACE",
        ["Overview", "AI Waste Scanner", "Reuse & Disposal Guide", "Waste Analytics", "Detection History", "Model Information"],
        label_visibility="visible"
    )
    st.markdown("---")
    st.markdown("**🌱 Small actions. Cleaner future.**")
    st.caption("AI-assisted sorting • Reuse ideas • Responsible recycling")
    st.markdown("---")
    st.caption("Prototype for educational use. Always verify local waste rules.")

# ---------- Overview ----------
if page == "Overview":
    hero("AI-POWERED SUSTAINABILITY PLATFORM", "See waste differently.", "Recognize common waste materials, explore better disposal choices, and turn everyday waste into a resource.")
    model_ready = MODEL_PATH.exists() and CLASSES_PATH.exists()
    hist = read_history()
    total = len(hist)
    avg_conf = hist["confidence"].mean() if total and "confidence" in hist else 0
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric_card("MODEL STATUS", "Ready" if model_ready else "Setup needed", "Trained image classifier")
    with c2: metric_card("TOTAL SCANS", f"{total:,}", "Saved on this device")
    with c3: metric_card("MATERIAL TYPES", "6", "TrashNet categories")
    with c4: metric_card("AVG. CONFIDENCE", f"{avg_conf:.1f}%" if total else "—", "From saved predictions")
    st.write("")
    left,right = st.columns([1.25, .75], gap="large")
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("♻️ From image to action")
        steps = [
            ("01","Capture","Upload a photo or use your camera."),
            ("02","Classify","The trained neural network predicts a material category."),
            ("03","Act responsibly","Review recycling, reuse, and safety guidance.")
        ]
        for n,t,d in steps:
            st.markdown(f"**{n} · {t}**  \n<span class='small-muted'>{d}</span>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("🌍 What can be recognized?")
        for key in ["cardboard","glass","metal","paper","plastic","trash"]:
            g = GUIDANCE[key]
            st.markdown(f"{g['emoji']} **{g['title']}**")
        st.markdown("</div>", unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="tip">💡 <b>Eco tip:</b> Clean, dry, and correctly separated materials are easier to recycle. When in doubt, check your local municipal collection rules.</div>', unsafe_allow_html=True)
    if not model_ready:
        st.warning("Add the trained model and class_names.json to the `models` folder to enable scanning.")

# ---------- AI Scanner ----------
elif page == "AI Waste Scanner":
    hero("LIVE CLASSIFICATION", "AI Waste Scanner", "Upload an image or capture a live photo. Get a prediction, confidence score, and practical next steps.")
    model, classes = require_model()
    source = st.segmented_control("IMAGE SOURCE", ["Upload image", "Camera"], default="Upload image")
    image_file = None
    source_label = "upload"
    if source == "Upload image":
        image_file = st.file_uploader("Drop a waste image here", type=["jpg","jpeg","png","webp"])
    else:
        image_file = st.camera_input("Capture waste using your camera")
        source_label = "camera"
    if image_file:
        image = Image.open(image_file).convert("RGB")
        a,b = st.columns([.9,1.1], gap="large")
        with a:
            st.image(image, caption="Image submitted for analysis", use_container_width=True)
        with b:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.subheader("Ready to analyze?")
            st.write("The classifier compares the image with the six categories learned during training.")
            run = st.button("✨ Analyze waste image", type="primary", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            if run:
                try:
                    with st.spinner("Analyzing image with the neural network..."):
                        label, confidence, top3 = predict_image(model, classes, image)
                    st.session_state["last_prediction"] = {
                        "label":label, "confidence":confidence, "top3":top3,
                        "image":image, "source":source_label,
                        "filename":getattr(image_file, "name", "camera_capture")
                    }
                    save_prediction(label, confidence, source_label, getattr(image_file, "name", "camera_capture"))
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
    result = st.session_state.get("last_prediction")
    if result:
        st.write("")
        st.subheader("🔎 Analysis result")
        label = result["label"].lower()
        g = GUIDANCE.get(label, GUIDANCE["trash"])
        r1,r2,r3 = st.columns([1,1,1])
        with r1: metric_card("PREDICTED MATERIAL", f"{g['emoji']} {g['title']}", "Top model prediction")
        with r2: metric_card("CONFIDENCE", f"{result['confidence']:.1f}%", "Model score for top class")
        with r3: metric_card("RECOMMENDED STREAM", g["stream"], "Verify local acceptance rules")
        if result["confidence"] < CONFIDENCE_THRESHOLD:
            st.warning("The model is not very certain. Try a clearer, well-lit photo with one item filling most of the frame.")
        else:
            st.success("The model found a strongest match. Please visually verify the item before sorting.")
        x,y = st.columns([1,1], gap="large")
        with x:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Top predictions**")
            chart_df = pd.DataFrame(result["top3"], columns=["Material","Score"])
            fig = px.bar(chart_df, x="Score", y="Material", orientation="h",
                         text=chart_df["Score"].map(lambda v:f"{v:.1f}%"))
            fig.update_traces(marker_color="#13A879", textposition="outside")
            fig.update_layout(height=245, margin=dict(l=5,r=30,t=10,b=5),
                              xaxis_title="Model score (%)", yaxis_title="", showlegend=False,
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with y:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown(f"### {g['emoji']} Next best action")
            st.write(g["action"])
            st.markdown("**Possible reuse**")
            st.write(g["reuse"])
            st.markdown("**Safety note**")
            st.write(g["avoid"])
            st.markdown("</div>", unsafe_allow_html=True)
        st.caption("This is image-level classification, not object detection. If multiple objects appear, the model may classify the dominant visual pattern.")

# ---------- Reuse and disposal guide ----------
elif page == "Reuse & Disposal Guide":
    hero("CIRCULAR ECONOMY ASSISTANT", "Give materials a second life.", "Explore responsible recycling routes and safe reuse ideas for each detected category.")
    selected = st.selectbox("Choose a material", list(GUIDANCE.keys()), format_func=lambda x: f"{GUIDANCE[x]['emoji']} {GUIDANCE[x]['title']}")
    g = GUIDANCE[selected]
    a,b = st.columns([1,1], gap="large")
    with a:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(f"## {g['emoji']} {g['title']}")
        st.markdown('<span class="pill">Recommended stream</span>', unsafe_allow_html=True)
        st.subheader(g["stream"])
        st.write(g["action"])
        st.markdown("</div>", unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("✨ Reuse possibilities")
        st.write(g["reuse"])
        st.subheader("⚠️ Safety reminder")
        st.write(g["avoid"])
        st.markdown("</div>", unsafe_allow_html=True)
    st.info("Guidance is general. Accepted materials and collection systems differ by city and waste contractor.")

# ---------- Analytics ----------
elif page == "Waste Analytics":
    hero("INSIGHTS & IMPACT", "Your waste dashboard.", "Understand what has been scanned in this session and explore category-level patterns.")
    df = read_history()
    if df.empty:
        st.info("No saved predictions yet. Visit AI Waste Scanner and classify a few images to populate analytics.")
    else:
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
        counts = df["predicted_class"].value_counts().reset_index()
        counts.columns = ["Material","Scans"]
        a,b,c = st.columns(3)
        with a: metric_card("TOTAL SCANS", f"{len(df):,}", "All saved predictions")
        with b: metric_card("MOST SCANNED", str(counts.iloc[0]["Material"]).title(), f"{int(counts.iloc[0]['Scans'])} scans")
        with c: metric_card("MEAN CONFIDENCE", f"{df['confidence'].mean():.1f}%", "Across saved predictions")
        l,r = st.columns(2, gap="large")
        with l:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.subheader("Material distribution")
            fig = px.pie(counts, names="Material", values="Scans", hole=.58,
                         color_discrete_sequence=px.colors.sequential.Tealgrn)
            fig.update_layout(height=340, margin=dict(l=5,r=5,t=10,b=5),
                              paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with r:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.subheader("Confidence by category")
            fig = px.box(df, x="predicted_class", y="confidence", points="all")
            fig.update_layout(height=340, margin=dict(l=5,r=5,t=10,b=5),
                              xaxis_title="", yaxis_title="Confidence (%)",
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        st.subheader("Recent scan activity")
        st.dataframe(df.tail(15).iloc[::-1], use_container_width=True, hide_index=True)

# ---------- History ----------
elif page == "Detection History":
    hero("YOUR LOCAL RECORD", "Detection history.", "Review past classifications and export your scan records as a CSV file.")
    df = read_history()
    if df.empty:
        st.info("Your history is empty. Run a classification to create your first record.")
    else:
        st.dataframe(df.sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download detection history (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="ecovision_detection_history.csv",
            mime="text/csv",
            type="primary"
        )
        if st.button("Clear local history", help="This deletes the saved CSV history from this project folder."):
            HISTORY_PATH.unlink(missing_ok=True)
            st.success("Local history cleared. Refresh the page to update.")
            st.rerun()

# ---------- Model info ----------
elif page == "Model Information":
    hero("BEHIND THE PREDICTION", "How EcoVision AI works.", "A transfer-learning image classifier trained to recognize six common waste categories.")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("🧠 Model architecture")
    st.write("EfficientNetB0 transfer learning with a task-specific classification head. The notebook trains the classifier, fine-tunes selected layers, and evaluates it on a held-out test split.")
    st.write("**Input:** RGB image resized to 224 × 224 pixels.")
    st.write("**Output:** Scores for cardboard, glass, metal, paper, plastic, and trash.")
    st.write("**Task type:** Image-level classification. It does not draw bounding boxes or count multiple objects.")
    st.markdown("</div>", unsafe_allow_html=True)
    st.write("")
    m1,m2,m3 = st.columns(3)
    with m1: metric_card("BACKBONE", "EfficientNetB0", "Transfer learning")
    with m2: metric_card("INPUT SIZE", "224 × 224", "RGB image")
    with m3: metric_card("CLASSES", "6", "TrashNet categories")
    st.warning("Do not treat model confidence as a guarantee of correctness. Test with varied real-world images and report measured test-set metrics from your notebook rather than assuming performance.")

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#82948C;font-size:.8rem;'>"
    "♻️ EcoVision AI · Responsible waste decisions start with better information"
    "</div>",
    unsafe_allow_html=True
)
