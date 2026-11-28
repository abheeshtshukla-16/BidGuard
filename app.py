"""
BidGuard - minimal Streamlit frontend.

Run:  streamlit run app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from classifier import bert_available  # noqa: E402
from pipeline import run  # noqa: E402

CASES_DIR = ROOT / "data" / "synthetic" / "cases"
CASES_FILE = ROOT / "data" / "synthetic" / "cases.jsonl"
ICON = {"COMPLIANT": "✅ Compliant", "MISSING": "❌ Missing", "MISMATCH": "⚠️ Mismatch"}
COLOR = {"COMPLIANT": "#d9f2e3", "MISSING": "#f9d6d5", "MISMATCH": "#fdecc8"}

st.set_page_config(page_title="BidGuard", page_icon="🛡️", layout="wide")
st.title("🛡️ BidGuard")
st.caption("Automated compliance checker for e-procurement bids: document classification "
           "(TF-IDF + Linear SVM or fine-tuned DistilBERT), entity extraction (regex + spaCy NER) and rule-based eligibility checks.")


@st.cache_data
def load_cases():
    if not CASES_FILE.exists():
        return {}
    return {c["case_id"]: c for c in map(json.loads, CASES_FILE.open(encoding="utf-8"))}


def case_label(c):
    src = {"synthetic": "synthetic tender", "real_gem": "REAL GeM tender", "ocr_noise": "OCR-noisy docs"}[c["source"]]
    return f"{c['case_id']}  ·  {src}  ·  fault: {c['fault']}"


# ------------------------------------------------------------------ inputs
with st.sidebar:
    st.header("Input")
    mode = st.radio("Source", ["Sample test case", "Upload files"])
    models = {"TF-IDF + Linear SVM": "svm"}
    if bert_available():
        models["DistilBERT (fine-tuned)"] = "bert"
    model = models[st.radio("Document classifier", list(models),
                            help="DistilBERT appears once models/distilbert/ is downloaded from Colab")]
    ocr_fix = st.checkbox("OCR correction", value=True, help="Fix look-alike characters (0/O, 1/l, 5/S, 8/B) before extraction")
    case = None
    if mode == "Sample test case":
        cases = load_cases()
        if not cases:
            st.error("No test cases found. Run `python src/generate_data.py` first.")
            st.stop()
        ids = list(cases)
        default = next((i for i, k in enumerate(ids) if k.startswith("gem_")), 0)
        cid = st.selectbox("Test case", ids, index=default, format_func=lambda k: case_label(cases[k]))
        case = cases[cid]
        tender_file = CASES_DIR / cid / "tender.pdf"
        bidder_files = sorted((CASES_DIR / cid / "bidder").glob("*.pdf"))
        tender_name, bidder_names = None, None
        st.write(f"Tender: `{tender_file.name}`" + (f" ({case.get('tender_file')})" if case.get("tender_file") else ""))
        st.write(f"Bidder documents: {len(bidder_files)} PDFs")
    else:
        up_t = st.file_uploader("Tender document", type=["pdf", "txt"])
        up_b = st.file_uploader("Bidder documents", type=["pdf", "txt"], accept_multiple_files=True)
        tender_file, bidder_files = up_t, up_b or []
        tender_name = up_t.name if up_t else None
        bidder_names = [f.name for f in bidder_files]
    go = st.button("Check compliance", type="primary", use_container_width=True)

if not go:
    st.info("Pick a sample case (or upload a tender + bidder documents) and click **Check compliance**.")
    st.stop()
if not tender_file or not bidder_files:
    st.warning("Please provide a tender and at least one bidder document.")
    st.stop()

with st.spinner("Running pipeline..."):
    report = run(tender_file, bidder_files, tender_name, bidder_names, ocr_fix=ocr_fix, model=model)

# ------------------------------------------------------------------ verdict
res = report["compliance"]
counts = pd.Series([r["status"] for r in res]).value_counts()
if not res:
    st.warning("No eligibility requirements could be extracted from the tender.")
elif report["eligible"]:
    st.success("### ✅ Bidder is ELIGIBLE: all requirements satisfied")
else:
    st.error("### ❌ Bidder is NOT ELIGIBLE: see flagged requirements below")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Requirements", len(res))
c2.metric("✅ Compliant", int(counts.get("COMPLIANT", 0)))
c3.metric("❌ Missing", int(counts.get("MISSING", 0)))
c4.metric("⚠️ Mismatch", int(counts.get("MISMATCH", 0)))

# ------------------------------------------------------------------ compliance table
st.subheader("Compliance report")
rows = []
expected = {e["type"]: e["status"] for e in case["expected"]} if case else {}
for r in res:
    row = {"Requirement": r["requirement"], "Status": ICON[r["status"]], "Reason": r["reason"],
           "Evidence": r["evidence"], "Document": r["file"]}
    if case:
        exp = expected.get(r["type"])
        row["Ground truth"] = ICON.get(exp, "-")
        row["Correct?"] = "✔" if exp == r["status"] else "✘"
    rows.append(row)
df = pd.DataFrame(rows)


def colour(v):
    for k, icon in ICON.items():
        if v == icon:
            return f"background-color: {COLOR[k]}"
    return ""


st.dataframe(df.style.map(colour, subset=["Status"]), use_container_width=True, hide_index=True)
if case:
    st.caption(f"Injected fault for this test case: **{case['fault']}**"
               + (f" (target: {case['fault_target']})" if case.get("fault_target") else ""))

# ------------------------------------------------------------------ details
left, right = st.columns(2)
with left:
    st.subheader("Tender requirements (parsed)")
    t = report["tender"]
    st.write(f"**Bid no:** {t['bid_no'] or '-'}  ·  **Bid end date:** {t['bid_end_date'] or '-'}  ·  "
             f"**MSE exemption:** {'Yes' if t['mse_exemption'] else 'No'}")
    for r in report["requirements"]:
        st.write(f"- {r}")
    with st.expander("Tender text"):
        st.text(report["tender_text"][:6000])
with right:
    st.subheader("Bidder documents")
    docs = pd.DataFrame([{"File": d["file"], "Predicted type": d["type"], "Confidence": f"{d['confidence']:.0%}",
                          "Extracted fields": ", ".join(f"{k}={v}" for k, v in d["fields"].items() if v is not None)}
                         for d in report["documents"]])
    st.dataframe(docs, use_container_width=True, hide_index=True)
    for d in report["documents"]:
        with st.expander(f"{d['file']}: {d['type']}"):
            st.text(d["text"])

st.download_button("Download report (JSON)",
                   json.dumps({k: v for k, v in report.items() if k != "tender_text"}, default=str, indent=2),
                   file_name="bidguard_report.json", mime="application/json")
