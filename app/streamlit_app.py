"""Web demo (extra points): upload photos or take one with the webcam, get them back anonymised.

Run: streamlit run app/streamlit_app.py
Works out of the box with Viola-Jones; HOG+SVM and YOLO appear once their weights exist in models/.
"""

import io
import sys
import zipfile
from pathlib import Path

import cv2
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anoncv import pipeline  # noqa: E402
from anoncv.preprocessing import decode_image  # noqa: E402
from anoncv.utils import PROJECT_ROOT, load_config  # noqa: E402

cfg = load_config()
models = PROJECT_ROOT / cfg["paths"]["models"]

st.set_page_config(page_title="Face Anonymizer", layout="wide")
st.title("Face anonymizer")
st.write("Every detected face is hidden before the image leaves this page.")

options = ["viola-jones"] + (["hog-svm"] if (models / "hog_svm.joblib").exists() else []) \
    + (["yolo"] if (models / "best.pt").exists() else [])
name = st.sidebar.selectbox("Detector", options, index=len(options) - 1)
cfg = pipeline.configure(cfg, name)

# Maximum = the operating point chosen on validation, where a missed face costs more than a wrong blur.
# The lower levels suit close-up photos, where a large wrong blur is more visible than in a crowd.
STRICTER = {"yolo": {"High": 0.05, "Medium": 0.16, "Low": 0.4}, "hog-svm": {"High": -0.2, "Medium": 0.0, "Low": 0.3}}
if name in STRICTER:
    levels = {**STRICTER[name], "Maximum": cfg["postprocessing"]["min_score"]}
    level = st.sidebar.select_slider("Sensitivity", ["Low", "Medium", "High", "Maximum"], value="Maximum",
                                     help="Lower it to remove wrong blurs. Check the result: some faces may stay visible.")
    cfg["postprocessing"]["min_score"] = levels[level]
    st.sidebar.caption(f"Score threshold: {levels[level]:g}")
cfg["anonymization"]["method"] = st.sidebar.selectbox("Method", ["gaussian", "pixelate", "fill"])
cfg["anonymization"]["shape"] = st.sidebar.selectbox("Shape", ["ellipse", "rect"])
cfg["postprocessing"]["box_margin"] = st.sidebar.slider("Box margin", 0.0, 0.6, cfg["postprocessing"]["box_margin"])


@st.cache_resource
def detector(name: str):
    if name == "viola-jones":
        from anoncv.detection.classical import viola_jones

        return viola_jones(cfg)
    if name == "hog-svm":
        import joblib

        from anoncv.detection import classical

        clf = joblib.load(models / "hog_svm.joblib")
        return lambda img: classical.detect(img, clf, cfg)
    from anoncv.detection import deep

    return deep.detector(deep.load(str(models / "best.pt")), cfg)


shot = st.camera_input("Webcam")
sources = ([shot] if shot else []) + st.file_uploader(
    "Or upload one or more photos", type=["jpg", "jpeg", "png", "heic", "heif"], accept_multiple_files=True)

results = []  # (file name, JPEG bytes)
for i, source in enumerate(sources):
    try:
        img = decode_image(source.getvalue())
    except ValueError:
        st.error(f"{source.name}: not a readable image, skipped")
        continue
    res = pipeline.anonymize_image(img, detector(name), cfg)
    left, right = st.columns(2)
    left.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=source.name)
    right.image(cv2.cvtColor(res["image"], cv2.COLOR_BGR2RGB), caption=f"{len(res['boxes'])} areas hidden")
    # a new JPEG carries only pixels: the metadata of the original (GPS position, date, phone) is left out
    data = cv2.imencode(".jpg", res["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    results.append((f"{i + 1:02d}_{Path(source.name).stem}_anon.jpg", data))
    right.download_button("Download", data, results[-1][0], "image/jpeg", key=f"download_{i}", on_click="ignore")

if len(results) > 1:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        for file_name, data in results:
            z.writestr(file_name, data)
    st.download_button(f"Download all {len(results)} photos (zip)", archive.getvalue(), "anonymized.zip",
                       "application/zip", type="primary", on_click="ignore")
