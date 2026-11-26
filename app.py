"""Persian NLP / ParsBERT v2 portfolio prototype: streamlit run app.py"""
from __future__ import annotations
import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from inference import CLASS_NAMES, PERSIAN_NAMES, MAX_LENGTH, load_pipeline, predict, model_location

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Persian Emotion Lab | NLP Research", page_icon="🧠", layout="wide")
st.markdown("""
<style>
.stApp {background: radial-gradient(circle at top right, #132337 0%, #080e18 65%); color: #e7eff6}
[data-testid="stSidebar"] {background: #0b1627;}
[data-testid="stMetric"] {background:#132335;border:1px solid #294056;border-radius:12px;padding:12px}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading fine-tuned ParsBERT model…")
def cached_pipeline():
    return load_pipeline()


LABEL_MEANING = {label: PERSIAN_NAMES[label] for label in CLASS_NAMES}


def show_result(result):
    st.subheader(f"{PERSIAN_NAMES[result['prediction']]} · {result['prediction'].title()}")
    st.metric("Model's top softmax score", f"{result['model_score']:.1%}")
    st.caption("This is an uncalibrated model score, not a reliable measurement of a person's feelings.")
    if result["input_truncated"]:
        st.warning(f"The input was {result['tokens_before_truncation']} tokens; the model read only its first {MAX_LENGTH}. Try shorter sentences.")
    st.markdown("**All seven class scores**")
    for label in CLASS_NAMES:
        v=result['scores'][label]
        st.write(f"{PERSIAN_NAMES[label]} · {label} — {v:.1%}")
        st.progress(max(0., min(1., v)))

with st.sidebar:
    st.title("🧠 Persian NLP Lab")
    st.caption("PARSBERT v2 · RESEARCH PROTOTYPE")
    st.divider()
    st.write("**Language:** Persian / فارسی")
    st.write("**Architecture:** Fine-tuned ParsBERT")
    st.write("**Classes:** 7 emotions")
    st.write("**Max length:** 128 subword tokens")
    st.divider()
    st.warning("Research demonstration, not a psychological or clinical assessment. Some labels are unreliable, and model performance is limited.")

st.caption("MULTILINGUAL NLP · MODEL EVALUATION · RESPONSIBLE AI")
st.title("Persian Emotion Recognition Lab")
st.write("Explore how an NLP classifier predicts emotional categories in written Persian text — and investigate what happens when the training labels are noisy.")

single, batch, research = st.tabs(["💬 Try the model", "📚 Batch analysis", "🔬 Research findings"])

with single:
    st.subheader("Analyze a Persian sentence")
    demo_samples = {
        "Write my own": "",
        "Happiness (example)": "امروز خبر خیلی خوبی شنیدم و از خوشحالی گریه کردم",
        "Sadness (example)": "خیلی دلم برای خانواده‌ام تنگ شده است",
        "Surprise (example)": "باورم نمیشه این اتفاق افتاده!",
    }
    selected = st.selectbox("Choose input", list(demo_samples))
    value=st.text_area("Persian text", value=demo_samples[selected], height=135, key=f"input_{selected}", placeholder="متن فارسی را اینجا بنویسید...")
    if st.button("Analyze text", type="primary"):
        try:
            result=predict(value, cached_pipeline())
            show_result(result)
            st.download_button("Download result (JSON)", json.dumps(result, ensure_ascii=False, indent=2), "persian_emotion_result.json", "application/json")
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Model loading or inference failed: {exc}")
    st.caption("Sample texts demonstrate app inputs only; their names are not certified ground-truth emotion labels.")

with batch:
    st.subheader("Analyze a CSV of Persian sentences")
    st.write("Upload a UTF-8 CSV with a column named `text`. Up to 100 rows are processed locally within the running app.")
    upload=st.file_uploader("CSV file", type="csv", key="batch_file")
    if upload and st.button("Run batch classification"):
        try:
            if len(upload.getvalue()) > 2*1024*1024:
                raise ValueError("CSV is larger than 2 MB")
            frame=pd.read_csv(io.BytesIO(upload.getvalue()), encoding="utf-8-sig")
            if "text" not in frame.columns:
                raise ValueError("CSV needs a column named text")
            if len(frame)>100:
                raise ValueError("Limit batch to 100 rows")
            pipeline=cached_pipeline()
            results=[]
            prog=st.progress(0)
            for i, raw in enumerate(frame['text'].tolist()):
                try:
                    r=predict(raw, pipeline)
                    results.append({"text":r["text"],"prediction":r["prediction"],"model_score":round(r["model_score"],4),"truncated":r["input_truncated"],"error":""})
                except (ValueError, TypeError) as exc:
                    results.append({"text":str(raw)[:500],"prediction":"","model_score":None,"truncated":False,"error":str(exc)})
                prog.progress((i+1)/max(1,len(frame)))
            output=pd.DataFrame(results)
            st.dataframe(output, use_container_width=True, hide_index=True)
            st.download_button("Download predictions CSV", output.to_csv(index=False).encode("utf-8-sig"), "persian_emotion_predictions.csv", "text/csv")
        except Exception as exc:
            st.error(str(exc))

with research:
    st.subheader("What we found in our validation audit")
    a,b,c=st.columns(3)
    a.metric("Original-label agreement", "25.7%")
    b.metric("ParsBERT agreement", "33.3%")
    c.metric("Manually reviewed texts", "105")
    st.caption("Single-annotator, class-balanced diagnostic sample drawn from the validation split; not an independent test set. Differences are not statistically conclusive.")
    st.write("The manually reviewed texts suggest **annotation ambiguity and possible label-quality problems**. Fragmentation was not independently assessed in the manual review, so the chunking hypothesis remains untested.")
    st.write("**Historical v2 checkpoint** — validation accuracy approximately **28.0%**, macro-F1 approximately **0.267**. The model was selected using validation data; do not interpret these as independent test metrics.")
    st.write("**Key limitations:** social-media training domain, label imbalance, noisy/ambiguous emotions, unknown generalization to spoken Persian, 128-token truncation, and uncalibrated softmax outputs.")
    report=ROOT / 'research' / 'annotation_findings.md'
    if report.is_file():
        with st.expander("Read audit methodology and findings"):
            st.markdown(report.read_text(encoding='utf-8'))
        st.download_button("Download audit report", report.read_bytes(), "annotation_findings.md", "text/markdown")
    st.info("The application evaluates **text only**. Speech transcription, translation, and segmentation are separate experimental pipelines, not features of this release.")

st.divider()
st.caption("Research prototype · Original project developed collaboratively · New evaluation and deployment showcase · Not for consequential decisions")
