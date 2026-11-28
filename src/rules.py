"""
Stage 4 — Tender clause parsing + rule-based compliance checking.

parse_tender(text)  -> tender dict with a list of structured requirements
check_compliance(tender, docs) -> one result row per requirement:
    {requirement, status (COMPLIANT / MISSING / MISMATCH), evidence, reason}
"""
import re
from collections import Counter

from entities import (amount_after, date_after, is_valid_gstin,
                      is_valid_pan, names_match)

COMPLIANT, MISSING, MISMATCH = "COMPLIANT", "MISSING", "MISMATCH"

# Which bidder document type satisfies which requirement
REQ_DOC = {"gst": "GST", "pan": "PAN", "turnover": "TURNOVER", "experience": "EXPERIENCE", "emd": "EMD"}
REQ_LABEL = {
    "gst": "Valid GST registration",
    "pan": "PAN of the bidder",
    "turnover": "Minimum average annual turnover",
    "experience": "Years of past experience",
    "emd": "Earnest Money Deposit (EMD)",
}


def fmt_rs(v):
    if v is None:
        return "?"
    if v >= 1e7:
        return f"Rs {v / 1e7:.2f} Cr".replace(".00 ", " ")
    if v >= 1e5:
        return f"Rs {v / 1e5:.2f} Lakh".replace(".00 ", " ")
    return f"Rs {v:,.0f}"


# ---------------------------------------------------------------------------
# Tender parsing (keyword + regex rules). Works on synthetic tenders and on
# the "Bid Details" table of real GeM bid PDFs.
# ---------------------------------------------------------------------------
def clean_tender_text(text):
    text = re.sub(r"\(cid:\d+\)", " ", text)          # pdfplumber glyph codes
    text = re.sub(r"[^\x00-\x7F₹]+", " ", text)       # drop Hindi / non-ASCII
    return " ".join(text.split())


def parse_tender(raw_text):
    t = clean_tender_text(raw_text)
    tender = {"bid_no": None, "bid_end_date": None, "mse_exemption": False, "requirements": []}

    m = re.search(r"GEM/\d{4}/B/\d+", t)
    tender["bid_no"] = m.group(0) if m else None
    tender["bid_end_date"] = date_after(
        t, r"Bid End Date(?:/Time)?|last date (?:of|for) (?:bid )?submission|bids? (?:must|should) be submitted (?:by|on or before)",
        window=30)

    reqs = []
    # ---- GST / PAN ------------------------------------------------------
    if re.search(r"GST(?:IN)? (?:registration|certificate)|registered under GST", t, re.I):
        reqs.append({"type": "gst"})
    if re.search(r"\bPAN\b(?: card| number| of the)?", t):
        reqs.append({"type": "pan"})

    # ---- Turnover -------------------------------------------------------
    turnover = None
    m = re.search(r"Minimum Average Annual Turnover of the(?: bidder)?(?: \(For 3 Years\))?[^0-9]{0,8}"
                  r"(\d+(?:\.\d+)?)\s*Lakh", t, re.I)
    if m:
        turnover = round(float(m.group(1)) * 1e5)
    else:
        turnover = amount_after(t, r"average annual (?:financial )?turnover", window=80)
    if turnover:
        reqs.append({"type": "turnover", "min_amount": turnover})

    # ---- Experience -----------------------------------------------------
    years = None
    m = re.search(r"Years of Past Experience Required for[^0-9]{0,40}?(\d+)\s*Year", t, re.I)
    if not m:
        m = re.search(r"(?:at least|minimum(?: of)?|not less than)\s+(\d+)\s*(?:\(\w+\)\s*)?years?"
                      r"(?: of)?(?: \w+){0,3}? experience", t, re.I)
    if not m:
        m = re.search(r"experience of (?:at least |minimum )?(\d+)\s*years?", t, re.I)
    if m and int(m.group(1)) > 0:
        years = int(m.group(1))
        reqs.append({"type": "experience", "min_years": years})

    # ---- EMD ------------------------------------------------------------
    emd = None
    m = re.search(r"EMD Amount[^0-9]{0,5}(\d[\d,]*)", t, re.I)
    if m:
        emd = int(m.group(1).replace(",", ""))
    else:
        emd = amount_after(t, r"\bEMD\b|Earnest Money Deposit", window=60)
    if emd:
        reqs.append({"type": "emd", "amount": emd})

    # ---- MSE exemption --------------------------------------------------
    m = re.search(r"MSE (?:Exemption|Relaxation) for Years of Experience.{0,25}?\b(Yes|No)\b", t, re.I)
    if m:
        tender["mse_exemption"] = m.group(1).lower() == "yes"
    elif re.search(r"\bMSEs?\b[^.]{0,80}\bexempted from\b", t, re.I):
        tender["mse_exemption"] = True

    tender["requirements"] = reqs
    return tender


def describe_requirement(r):
    base = REQ_LABEL[r["type"]]
    if r["type"] == "turnover":
        return f"{base} >= {fmt_rs(r['min_amount'])}"
    if r["type"] == "experience":
        return f"{base} >= {r['min_years']} year(s)"
    if r["type"] == "emd":
        return f"{base} of {fmt_rs(r['amount'])}"
    return base


# ---------------------------------------------------------------------------
# Compliance checking
# ---------------------------------------------------------------------------
def reference_name(docs):
    """Bidder name taken from the GST certificate, else the most common name."""
    for d in docs:
        if d["type"] == "GST" and d["fields"].get("company_name"):
            return d["fields"]["company_name"]
    names = [d["fields"].get("company_name") for d in docs if d["fields"].get("company_name")]
    return Counter(names).most_common(1)[0][0] if names else None


def _check_doc(req, doc, ref_name, gstin, bid_end):
    """Return (ok, reason, evidence) for one requirement against one document."""
    f = doc["fields"]
    name = f.get("company_name")
    if req["type"] != "gst" and not names_match(name, ref_name):
        return False, f"Name on document '{name}' does not match bidder '{ref_name}'", name

    t = req["type"]
    if t == "gst":
        g = f.get("gstin")
        if not is_valid_gstin(g):
            return False, f"GSTIN {'invalid' if g else 'not found'} ({g})", g
        return True, f"Valid GSTIN {g}", g
    if t == "pan":
        p = f.get("pan")
        if not is_valid_pan(p):
            return False, f"PAN {'invalid' if p else 'not found'}", p
        if gstin and gstin[2:12] != p:
            return False, f"PAN {p} does not match PAN inside GSTIN ({gstin[2:12]})", p
        return True, f"PAN {p} consistent with GSTIN", p
    if t == "turnover":
        v = f.get("avg_turnover")
        if v is None:
            return False, "Turnover figure not found", None
        if v < req["min_amount"]:
            return False, f"Average turnover {fmt_rs(v)} < required {fmt_rs(req['min_amount'])}", fmt_rs(v)
        return True, f"Average turnover {fmt_rs(v)} >= {fmt_rs(req['min_amount'])}", fmt_rs(v)
    if t == "experience":
        y = f.get("exp_years")
        if y is None:
            return False, "Experience period not found", None
        if y < req["min_years"]:
            return False, f"Experience {y:.1f} yrs < required {req['min_years']} yrs", f"{y:.1f} yrs"
        return True, f"Experience {y:.1f} yrs >= {req['min_years']} yrs", f"{y:.1f} yrs"
    if t == "emd":
        a, vu = f.get("emd_amount"), f.get("valid_until")
        if a is None or a < req["amount"]:
            return False, f"EMD amount {fmt_rs(a)} < required {fmt_rs(req['amount'])}", fmt_rs(a)
        if bid_end and vu and vu < bid_end:
            return False, f"EMD/BG expired on {vu} (bid end date {bid_end})", str(vu)
        return True, f"EMD {fmt_rs(a)} valid till {vu}", fmt_rs(a)
    raise ValueError(t)


def check_compliance(tender, docs):
    """
    tender: output of parse_tender()
    docs:   list of {"file": str, "type": "GST"|"PAN"|..., "fields": {...}}
    """
    ref_name = reference_name(docs)
    gst_docs = [d for d in docs if d["type"] == "GST" and d["fields"].get("gstin")]
    gstin = gst_docs[0]["fields"]["gstin"] if gst_docs else None
    bid_end = tender.get("bid_end_date")

    msme_ok = any(d["type"] == "MSME" and d["fields"].get("udyam_no")
                  and names_match(d["fields"].get("company_name"), ref_name) for d in docs)
    exempt = tender.get("mse_exemption") and msme_ok

    results = []
    for req in tender["requirements"]:
        row = {"requirement": describe_requirement(req), "type": req["type"]}
        candidates = [d for d in docs if d["type"] == REQ_DOC[req["type"]]]
        if exempt and req["type"] in ("turnover", "experience", "emd"):
            row.update(status=COMPLIANT, evidence="Udyam (MSME) certificate",
                       reason="Exempted: bidder is a registered MSE and tender allows MSE exemption", file="")
        elif not candidates:
            row.update(status=MISSING, evidence="", file="",
                       reason=f"No {REQ_DOC[req['type']]} document found in bid")
        else:
            checks = [(_check_doc(req, d, ref_name, gstin, bid_end), d) for d in candidates]
            passed = [c for c in checks if c[0][0]]
            (ok, reason, ev), d = (passed or checks)[0]
            row.update(status=COMPLIANT if ok else MISMATCH, reason=reason,
                       evidence="" if ev is None else str(ev), file=d.get("file", ""))
        results.append(row)
    return results
