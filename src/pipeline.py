"""
BidGuard end-to-end pipeline.

    tender file + bidder files
        -> (1) text extraction       extract_text.py
        -> (2) document classification classifier.py (TF-IDF + best classic model)
        -> (3) entity extraction       entities.py   (regex + spaCy NER)
        -> (4) compliance rules        rules.py
        -> report

Usage:  python src/pipeline.py data/synthetic/cases/case_000
"""
import json
import sys
from pathlib import Path

from classifier import BertClassifier, DocClassifier
from entities import extract_fields
from extract_text import extract_text
from rules import COMPLIANT, check_compliance, describe_requirement, parse_tender

_clf = {}


def get_classifier(kind="svm"):
    """kind = 'svm' (TF-IDF + Linear SVM) or 'bert' (fine-tuned DistilBERT, if downloaded)."""
    if kind not in _clf:
        _clf[kind] = BertClassifier() if kind == "bert" else DocClassifier()
    return _clf[kind]


def analyse_document(file, filename=None, name_method="combined", ocr_fix=True, model="svm"):
    text = extract_text(file, filename)
    doc_type, conf = get_classifier(model).predict(text)
    return {"file": filename or Path(str(file)).name, "type": doc_type, "confidence": round(conf, 3),
            "fields": extract_fields(text, doc_type, name_method, ocr_fix), "text": text}


def run(tender_file, bidder_files, tender_name=None, bidder_names=None, name_method="combined", ocr_fix=True,
        model="svm"):
    """Files may be paths or file-like objects (with matching *_names)."""
    tender_text = extract_text(tender_file, tender_name)
    tender = parse_tender(tender_text)
    names = bidder_names or [None] * len(bidder_files)
    docs = [analyse_document(f, n, name_method, ocr_fix, model) for f, n in zip(bidder_files, names)]
    results = check_compliance(tender, docs)
    return {
        "tender": tender,
        "tender_text": tender_text,
        "requirements": [describe_requirement(r) for r in tender["requirements"]],
        "documents": docs,
        "compliance": results,
        "eligible": bool(results) and all(r["status"] == COMPLIANT for r in results),
    }


def run_case_dir(case_dir, **kw):
    case_dir = Path(case_dir)
    files = sorted((case_dir / "bidder").glob("*.pdf"))
    return run(case_dir / "tender.pdf", files, **kw)


if __name__ == "__main__":
    report = run_case_dir(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic/cases/case_000")
    for d in report["documents"]:
        print(f"{d['file']:<16} -> {d['type']:<11} ({d['confidence']:.2f})  {d['fields']}")
    print()
    for r in report["compliance"]:
        print(f"[{r['status']:<9}] {r['requirement']:<45} {r['reason']}")
    print("\nELIGIBLE" if report["eligible"] else "\nNOT ELIGIBLE")
    _ = json  # (json import kept for users who want json.dumps(report, default=str))
