"""
BidGuard evaluation. Produces reports/results.md (+ plots) with:

  A. Tender clause parsing   - on the 6 REAL GeM tenders (hand-verified) and on synthetic tenders
  B. Entity extraction       - per-field accuracy; company name: regex rules vs spaCy NER vs combined
  C. End-to-end compliance   - flag accuracy, per-flag precision/recall/F1, per-fault detection
                                (the main deliverable)

Run `python src/classifier.py` first (document classification results live there).
Usage:  python src/evaluate.py
"""
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import matplotlib
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from entities import extract_fields, normalize_name
from extract_text import extract_text
from pipeline import run_case_dir
from rules import COMPLIANT, MISMATCH, MISSING, parse_tender

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SYN = ROOT / "data" / "synthetic"
GEM = ROOT / "data" / "gem_tenders"
REPORTS = ROOT / "reports"
STATUSES = [COMPLIANT, MISSING, MISMATCH]


def pct(x):
    return f"{100 * x:.1f}%"


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def tender_fields(t):
    req = {r["type"]: r for r in t["requirements"]}
    bid_end = t["bid_end_date"]
    return {"turnover": req.get("turnover", {}).get("min_amount"),
            "experience": req.get("experience", {}).get("min_years"),
            "emd": req.get("emd", {}).get("amount"),
            "mse_exemption": bool(t["mse_exemption"]),
            "bid_end_date": bid_end.isoformat() if isinstance(bid_end, date) else bid_end}


# ---------------------------------------------------------------------------
# A. Tender parsing
# ---------------------------------------------------------------------------
def eval_tender_parsing(cases):
    out = []
    # real GeM PDFs
    expected = {k: v for k, v in json.loads((GEM / "expected.json").read_text()).items() if not k.startswith("_")}
    correct = Counter()
    for fname, exp in expected.items():
        got = tender_fields(parse_tender(extract_text(GEM / fname)))
        for k, v in exp.items():
            correct[k] += got[k] == v
    real = pd.DataFrame([{"field": k, "correct": f"{correct[k]}/{len(expected)}",
                          "accuracy": pct(correct[k] / len(expected))} for k in expected[next(iter(expected))]])
    out.append("### A1. Real GeM tender PDFs (6 documents, hand-verified)\n\n" + md_table(real))

    # synthetic tenders
    syn = [c for c in cases if c["source"] == "synthetic"]
    correct, req_set = Counter(), 0
    for c in syn:
        got = parse_tender(extract_text(SYN / "cases" / c["case_id"] / "tender.pdf"))
        g, e = tender_fields(got), tender_fields(c["tender"])
        for k in e:
            correct[k] += g[k] == e[k]
        req_set += sorted(r["type"] for r in got["requirements"]) == sorted(r["type"] for r in c["tender"]["requirements"])
    rows = [{"field": k, "correct": f"{correct[k]}/{len(syn)}", "accuracy": pct(correct[k] / len(syn))} for k in correct]
    rows.append({"field": "exact requirement set", "correct": f"{req_set}/{len(syn)}", "accuracy": pct(req_set / len(syn))})
    out.append(f"### A2. Synthetic tenders ({len(syn)} PDFs, 3 layouts)\n\n" + md_table(pd.DataFrame(rows)))
    return "\n\n".join(out), real


# ---------------------------------------------------------------------------
# B. Entity extraction (given the true document type)
# ---------------------------------------------------------------------------
def _same(field, got, exp):
    if exp is None:
        return got is None
    if field == "company_name":
        return normalize_name(got) == normalize_name(exp)
    if field == "exp_years":
        return got is not None and abs(got - exp) <= 0.05
    if isinstance(got, date):
        got = got.isoformat()
    return got == exp


def eval_entities():
    df = pd.read_csv(SYN / "docs.csv")
    df["f"] = df.fields.apply(json.loads)
    df = df[~df.f.apply(lambda f: f.get("_partial", False))]   # skip docs whose lines were dropped
    hits, totals = Counter(), Counter()
    name_hits = Counter()
    for row in df.itertuples():
        got = extract_fields(row.text, row.doc_type)
        for field, exp in row.f.items():
            if field.startswith("_") or field in ("exp_start", "exp_end"):
                continue
            totals[field] += 1
            hits[field] += _same(field, got.get(field), exp)
        for method in ("rules", "spacy", "combined"):
            g = got["company_name"] if method == "combined" else \
                extract_fields(row.text, "OTHER", name_method=method)["company_name"]
            name_hits[method] += _same("company_name", g, row.f["company_name"])
    fields = pd.DataFrame([{"field": k, "n": totals[k], "accuracy": pct(hits[k] / totals[k])}
                           for k in totals])
    names = pd.DataFrame([{"method": m, "accuracy": pct(name_hits[m] / len(df))}
                          for m in ("rules", "spacy", "combined")])
    names["method"] = names.method.map({"rules": "Regex / label rules only", "spacy": "spaCy NER only (en_core_web_sm)",
                                        "combined": "Combined (rules, then spaCy fallback)"})
    txt = (f"Evaluated on {len(df)} documents (all 4 templates, docs with dropped lines excluded).\n\n"
           f"### B1. Field-level accuracy\n\n{md_table(fields)}\n\n"
           f"### B2. Company-name extraction: rules vs. spaCy\n\n{md_table(names)}")
    return txt, fields, names


# ---------------------------------------------------------------------------
# C. End-to-end compliance flags
# ---------------------------------------------------------------------------
def eval_end_to_end(cases, tag="clean", ocr_fix=True):
    y_true, y_pred, failures = [], [], []
    per_source = defaultdict(lambda: Counter())
    fault_det = defaultdict(lambda: [0, 0])
    doc_correct = doc_total = 0

    for c in cases:
        rep = run_case_dir(SYN / "cases" / c["case_id"], ocr_fix=ocr_fix)
        pred = {r["type"]: r for r in rep["compliance"]}
        truth_types = {d["file"]: d["type"] for d in c["docs"]}
        for d in rep["documents"]:
            doc_total += 1
            doc_correct += d["type"] == truth_types[d["file"]]
        case_ok = True
        for e in c["expected"]:
            p = pred.get(e["type"], {"status": "NOT_PARSED", "reason": "requirement not found in tender"})
            y_true.append(e["status"])
            y_pred.append(p["status"])
            ok = p["status"] == e["status"]
            case_ok &= ok
            per_source[c["source"]]["req_total"] += 1
            per_source[c["source"]]["req_ok"] += ok
            if not ok and len(failures) < 12:
                failures.append({"case": c["case_id"], "requirement": e["type"], "expected": e["status"],
                                 "predicted": p["status"], "pipeline reason": p["reason"][:90]})
        per_source[c["source"]]["cases"] += 1
        per_source[c["source"]]["case_ok"] += case_ok
        eligible_true = all(e["status"] == COMPLIANT for e in c["expected"])
        per_source[c["source"]]["verdict_ok"] += rep["eligible"] == eligible_true
        # did we catch the injected fault? (only where it actually changes the truth)
        if c["fault"] != "clean" and not eligible_true:
            fault_det[c["fault"]][1] += 1
            fault_det[c["fault"]][0] += not rep["eligible"] and all(
                pred.get(e["type"], {}).get("status") == e["status"]
                for e in c["expected"] if e["status"] != COMPLIANT)
        elif c["fault"] == "clean":
            fault_det["clean (no false alarm)"][1] += 1
            fault_det["clean (no false alarm)"][0] += rep["eligible"]

    labels = STATUSES + (["NOT_PARSED"] if "NOT_PARSED" in y_pred else [])
    rep_dict = classification_report(y_true, y_pred, labels=STATUSES, output_dict=True, zero_division=0)
    acc = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)

    flags = pd.DataFrame([{"flag": s, "precision": f"{rep_dict[s]['precision']:.3f}",
                           "recall": f"{rep_dict[s]['recall']:.3f}", "F1": f"{rep_dict[s]['f1-score']:.3f}",
                           "support": int(rep_dict[s]["support"])} for s in STATUSES])
    src = pd.DataFrame([{"test set": k, "cases": v["cases"],
                         "requirement-flag accuracy": pct(v["req_ok"] / v["req_total"]),
                         "case exact-match": pct(v["case_ok"] / v["cases"]),
                         "eligible / not-eligible verdict": pct(v["verdict_ok"] / v["cases"])}
                        for k, v in per_source.items()])
    faults = pd.DataFrame([{"fault injected": k, "cases": n, "correctly flagged": pct(h / n)}
                           for k, (h, n) in sorted(fault_det.items())])

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Greens", colorbar=False)
    ax.set_title("Compliance flags: expected vs predicted")
    plt.tight_layout()
    plt.savefig(REPORTS / f"compliance_confusion_{tag}.png", dpi=150)

    txt = (f"Document-type accuracy inside test cases: **{pct(doc_correct / doc_total)}** "
           f"({doc_correct}/{doc_total} PDFs, held-out template)\n\n"
           f"**Overall requirement-flag accuracy: {pct(acc)}** over {len(y_true)} requirement checks\n\n"
           f"### C1. By test set\n\n{md_table(src)}\n\n"
           f"### C2. Per-flag precision / recall\n\n{md_table(flags)}\n\n"
           f"### C3. Detection rate per injected fault\n\n{md_table(faults)}\n\n"
           f"![compliance confusion matrix](compliance_confusion_{tag}.png)\n\n"
           f"### C4. Failure examples\n\n" +
           (md_table(pd.DataFrame(failures)) if failures else "_No failures._"))
    return txt, acc


def main():
    REPORTS.mkdir(exist_ok=True)
    cases = [json.loads(l) for l in open(SYN / "cases.jsonl", encoding="utf-8")]
    print("A. tender parsing ...")
    a_txt, _ = eval_tender_parsing(cases)
    print("B. entity extraction ...")
    b_txt, fields, names = eval_entities()
    print("C. end-to-end compliance ...")
    c_txt, acc = eval_end_to_end([c for c in cases if c["source"] != "ocr_noise"], "clean")
    noisy = [c for c in cases if c["source"] == "ocr_noise"]
    n_txt, n_acc = eval_end_to_end(noisy, "ocr_noise") if noisy else ("_not generated_", None)
    abl = ""
    if noisy:
        _, raw_acc = eval_end_to_end(noisy, "ocr_noise_nofix", ocr_fix=False)
        _, clean_raw = eval_end_to_end([c for c in cases if c["source"] != "ocr_noise"], "clean_nofix", ocr_fix=False)
        abl = md_table(pd.DataFrame([
            {"test set": "clean cases", "without OCR correction": pct(clean_raw), "with OCR correction": pct(acc)},
            {"test set": "OCR-noise cases", "without OCR correction": pct(raw_acc), "with OCR correction": pct(n_acc)},
        ]))

    cls = json.loads((REPORTS / "classification.json").read_text()) if (REPORTS / "classification.json").exists() else None
    cls_txt = ""
    bert_json = ROOT / "models" / "distilbert_results.json"
    if cls and bert_json.exists():
        b = json.loads(bert_json.read_text())
        cls["results"].append({"model": "DistilBERT (fine-tuned, Colab)", "accuracy": b["accuracy"],
                               "macro_f1": b["macro_f1"]})
        if b.get("learning_curve"):
            lc = pd.concat([pd.read_csv(REPORTS / "learning_curve.csv"), pd.DataFrame(b["learning_curve"])])
            fig, ax = plt.subplots(figsize=(6.5, 4))
            for name, g in lc.groupby("model"):
                ax.plot(g.per_class, g.macro_f1, marker="o", label=name)
            ax.set_xscale("log")
            ax.set_xlabel("training documents per class (log scale)")
            ax.set_ylabel("macro-F1 (held-out template)")
            ax.set_title("Learning curve: classic models vs DistilBERT")
            ax.grid(alpha=0.3)
            ax.legend()
            plt.tight_layout()
            plt.savefig(REPORTS / "learning_curve_with_bert.png", dpi=150)
    if cls:
        cls_txt = (md_table(pd.DataFrame(cls["results"])) + f"\n\nBest: **{cls['best']}**\n\n"
                   "![confusion matrix](confusion_matrix.png)\n\n![learning curve](learning_curve.png)")
        if (REPORTS / "learning_curve_with_bert.png").exists():
            cls_txt += "\n\n![learning curve with DistilBERT](learning_curve_with_bert.png)"

    md = f"""# BidGuard - Evaluation Results

## 1. Document classification (TF-IDF + classic models, held-out template)

{cls_txt}

## 2. Tender clause parsing

{a_txt}

## 3. Entity extraction

{b_txt}

## 4. End-to-end compliance flags (main result)

Test cases use the held-out document template, light typos, and either a synthetic tender
(3 layouts) or one of the 6 real GeM tender PDFs.

{c_txt}

## 5. Stress test: OCR-style noise ({len(noisy)} cases)

Same kind of cases, but documents contain OCR look-alike errors (0/O, 1/l, 5/S, 8/B) anywhere -
including inside GSTIN / PAN / amounts / dates - plus unprotected typos and distractor sentences.
This shows how the rule-based extractors degrade on poor scans, and how much a simple
OCR-correction step (look-alike character fixing + GSTIN checksum) recovers.

### Ablation: requirement-flag accuracy with / without OCR correction

{abl}

### Results with OCR correction

{n_txt}
"""
    (REPORTS / "results.md").write_text(md)
    print(md)
    print(f"\nwritten -> {REPORTS / 'results.md'}")


if __name__ == "__main__":
    main()
