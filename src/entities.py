"""
Stage 3 — Entity extraction.

Two techniques are combined:
  * Regular expressions for fields that have a fixed format
    (GSTIN, PAN, Udyam number, dates, rupee amounts).
  * spaCy's pre-trained NER model (en_core_web_sm) as a fallback for the
    company name, which has no fixed format.

Every extractor returns plain Python values so the rule engine can compare
them against tender thresholds.
"""
import re
from datetime import date

# ---------------------------------------------------------------------------
# Regex patterns for structured Indian business identifiers
# ---------------------------------------------------------------------------
# GSTIN: 2-digit state code + 10-char PAN + entity number + 'Z' + checksum
GSTIN_RE = re.compile(r"\b(\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b")
# PAN: 5 letters, 4 digits, 1 letter
PAN_RE = re.compile(r"\b([A-Z]{5}\d{4}[A-Z])\b")
UDYAM_RE = re.compile(r"\b(UDYAM-[A-Z]{2}-\d{2}-\d{7})\b")

_GST_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def gstin_checksum(first14: str) -> str:
    """Official GSTIN check-character algorithm (mod-36, Luhn-like)."""
    factor, total = 2, 0
    for ch in reversed(first14):
        digit = factor * _GST_CHARS.index(ch)
        factor = 1 if factor == 2 else 2
        total += digit // 36 + digit % 36
    return _GST_CHARS[(36 - total % 36) % 36]


def is_valid_gstin(gstin: str) -> bool:
    if not gstin or not GSTIN_RE.fullmatch(gstin):
        return False
    return gstin_checksum(gstin[:14]) == gstin[14]


def is_valid_pan(pan: str) -> bool:
    return bool(pan) and bool(PAN_RE.fullmatch(pan))


# ---------------------------------------------------------------------------
# OCR correction (look-alike characters: 0/O, 1/l/I, 5/S, 8/B)
# ---------------------------------------------------------------------------
TO_DIGIT = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "S": "5", "B": "8"})
TO_LETTER = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B"})
_LOOK = "0-9OoIlSB"
GSTIN_LOOSE = re.compile(rf"\b[{_LOOK}]{{2}}[A-Z0-9]{{5}}[{_LOOK}]{{4}}[A-Z0-9][{_LOOK}A-Z][Z2][{_LOOK}A-Z]\b")
PAN_LOOSE = re.compile(rf"\b[A-Z0-9]{{5}}[{_LOOK}]{{4}}[A-Z0-9]\b")
UDYAM_LOOSE = re.compile(rf"\bUDYAM-([A-Z0-9]{{2}})-([{_LOOK}]{{2}})-([{_LOOK}]{{7}})\b")
# a whole token (not part of a longer word/ID) made of digits, look-alikes and separators
NUMERIC_TOKEN = re.compile(r"(?<![A-Za-z0-9])[0-9OoIlSB][0-9OoIlSB.,/\-]*[0-9OoIlSB](?![A-Za-z0-9])")


def _fix_gstin(tok):
    t = (tok[:2].translate(TO_DIGIT) + tok[2:7].translate(TO_LETTER) + tok[7:11].translate(TO_DIGIT)
         + tok[11].translate(TO_LETTER) + tok[12] + "Z")
    # last char is ambiguous: try it as-is, as a digit and as a letter; keep the one whose checksum is valid
    for last in dict.fromkeys([tok[14], tok[14].translate(TO_DIGIT), tok[14].translate(TO_LETTER)]):
        for twelve in dict.fromkeys([t[12], t[12].translate(TO_DIGIT), t[12].translate(TO_LETTER)]):
            cand = t[:12] + twelve + "Z" + last
            if is_valid_gstin(cand):
                return cand
    return tok


def _fix_pan(tok):
    cand = tok[:5].translate(TO_LETTER) + tok[5:9].translate(TO_DIGIT) + tok[9].translate(TO_LETTER)
    return cand if PAN_RE.fullmatch(cand) else tok


def _fix_numeric(m):
    tok = m.group(0)
    core = re.sub(r"[.,/\-]", "", tok)
    digits = sum(c.isdigit() for c in core)
    # only touch tokens that are mostly digits, e.g. "0S/03/2O26" or "2,0O,000"
    return tok.translate(TO_DIGIT) if digits >= 2 and digits / len(core) >= 0.6 else tok


def ocr_correct(text):
    """Undo common OCR look-alike errors in IDs, dates and amounts."""
    text = GSTIN_LOOSE.sub(lambda m: _fix_gstin(m.group(0)), text)
    text = UDYAM_LOOSE.sub(lambda m: "UDYAM-" + m.group(1).translate(TO_LETTER) + "-"
                           + m.group(2).translate(TO_DIGIT) + "-" + m.group(3).translate(TO_DIGIT), text)
    text = PAN_LOOSE.sub(lambda m: _fix_pan(m.group(0)), text)
    return NUMERIC_TOKEN.sub(_fix_numeric, text)


# ---------------------------------------------------------------------------
# Dates  (Indian documents are day-first)
# ---------------------------------------------------------------------------
_MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_MON = r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
DATE_RES = [
    # 05-03-2026, 05/03/2026, 05.03.2026
    (re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b"), "dmy"),
    # 5 March 2026, 5th Mar, 2026
    (re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?[\s-]+" + _MON + r",?[\s-]+(\d{4})\b", re.I), "dMy"),
    # March 5, 2026
    (re.compile(r"\b" + _MON + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", re.I), "Mdy"),
]


def find_dates(text):
    """Return a list of (start, end, datetime.date) for every date in text."""
    found = []
    for rx, kind in DATE_RES:
        for m in rx.finditer(text):
            g = m.groups()
            try:
                if kind == "dmy":
                    d = date(int(g[2]), int(g[1]), int(g[0]))
                elif kind == "dMy":
                    d = date(int(g[2]), _MONTHS[g[1][:3].lower()], int(g[0]))
                else:
                    d = date(int(g[2]), _MONTHS[g[0][:3].lower()], int(g[1]))
            except (ValueError, KeyError):
                continue
            found.append((m.start(), m.end(), d))
    found.sort()
    return found


def date_after(text, keyword_regex, window=40, dates=None):
    """First date that appears within `window` chars after a keyword match."""
    dates = dates if dates is not None else find_dates(text)
    for km in re.finditer(keyword_regex, text, re.I):
        for s, _, d in dates:
            if km.end() <= s <= km.end() + window:
                return d
    return None


# ---------------------------------------------------------------------------
# Rupee amounts: "Rs. 1,25,40,000/-", "INR 125.4 Lakh", "₹ 1.25 Crore", "43 Lakh (s)"
# ---------------------------------------------------------------------------
AMOUNT_RE = re.compile(
    r"(?P<cur>₹|\bRs\.?|\bINR|\bRupees)?\s*"
    r"(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?:/-)?\s*"
    r"(?P<unit>lakhs?|lacs?|crores?|cr\b)?",
    re.I,
)


def _amount_value(m):
    num = float(m.group("num").replace(",", ""))
    unit = (m.group("unit") or "").lower()
    if unit.startswith(("lakh", "lac")):
        num *= 1e5
    elif unit.startswith("cr"):
        num *= 1e7
    return round(num)


def find_amounts(text):
    """Return (start, value_in_rupees) for amounts that have a currency or a unit."""
    out = []
    for m in AMOUNT_RE.finditer(text):
        if m.group("cur") or m.group("unit"):
            out.append((m.start("num"), _amount_value(m)))
    return out


def parse_amount(text):
    """Parse a single amount string -> rupees (or None)."""
    am = find_amounts(text)
    return am[0][1] if am else None


def amount_after(text, keyword_regex, window=60):
    amounts = find_amounts(text)
    for km in re.finditer(keyword_regex, text, re.I):
        for s, v in amounts:
            if km.end() <= s <= km.end() + window:
                return v
    return None


# ---------------------------------------------------------------------------
# Company name
# ---------------------------------------------------------------------------
COMPANY_SUFFIX_RE = re.compile(
    r"\b(private limited|pvt\.? ?ltd\.?|limited|ltd\.?|llp|& co\.?|enterprises|services|solutions)\b", re.I)

# "Label: value" lines that usually carry the bidder's name
_NAME_LABELS = (
    r"legal name(?: of (?:the )?business)?|name of (?:the )?(?:taxpayer|enterprise|applicant|bidder|"
    r"contractor|firm|company|assessee|agency|business)(?: as per pan)?|enterprise name|bidder name|"
    r"name of assessee|bidder|applicant|issued to|name"
)
LABEL_RE = re.compile(r"^\s*(?:\d+\.\s*)?(" + _NAME_LABELS + r")\s*[:\-–]\s*(.+?)\s*$", re.I | re.M)
# Phrases such as "M/s ABC Pvt Ltd has ...", "certify that ABC Ltd has ...", "on behalf of ABC towards ..."
PHRASE_RES = [
    re.compile(r"\bM/[sS]\.?\s+(.+?)(?=\s*(?:,|\(|\bhas\b|\bhave\b|\bis\b|\bwas\b|\bhaving\b|\bbearing\b|$))", re.M),
    re.compile(r"certif(?:y|ied) that\s+(.+?)\s+(?:has|have|is|was)\b"),
    re.compile(r"on behalf of\s+(.+?)\s+(?:towards|for|in respect)\b"),
    re.compile(r"Principal Officer,\s*(.+?),"),
]
_STOP_LABEL_WORDS = re.compile(r"bank|beneficiary|authority|signatory|officer|client|trade|father|work", re.I)

_nlp = None


def get_nlp():
    """Load spaCy once (lazy, so modules that don't need it stay fast)."""
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    return _nlp


def _clean_name(s):
    s = re.sub(r"^(?:M/[sS]\.?\s*)", "", s.strip())
    return s.strip(" .,;:-–")


def name_by_rules(text):
    for m in LABEL_RE.finditer(text):
        if not _STOP_LABEL_WORDS.search(m.group(1)):
            return _clean_name(m.group(2))
    # label on its own line, value on the next line (e.g. PAN card layout)
    m = re.search(r"^\s*Name\s*$\n\s*(.+)$", text, re.M)
    if m:
        return _clean_name(m.group(1))
    for rx in PHRASE_RES:
        m = rx.search(text)
        if m:
            return _clean_name(m.group(1))
    return None


def name_by_spacy(text):
    doc = get_nlp()(text[:3000])
    orgs = [e.text for e in doc.ents if e.label_ == "ORG"]
    with_suffix = [o for o in orgs if COMPANY_SUFFIX_RE.search(o)]
    pick = (with_suffix or orgs or [None])[0]
    return _clean_name(pick) if pick else None


def extract_company_name(text, method="combined"):
    if method == "rules":
        return name_by_rules(text)
    if method == "spacy":
        return name_by_spacy(text)
    return name_by_rules(text) or name_by_spacy(text)


_LEGAL_WORDS = re.compile(
    r"\b(m/s|private|pvt|limited|ltd|llp|co|company|the)\b|[^a-z0-9 ]", re.I)


def normalize_name(name):
    """'M/s APEX Facility Services Pvt. Ltd.' -> 'apex facility services'"""
    if not name:
        return ""
    s = name.lower().replace("&", " ")
    s = _LEGAL_WORDS.sub(" ", s)
    return " ".join(s.split())


def names_match(a, b, threshold=85):
    from rapidfuzz import fuzz
    if not a or not b:
        return True  # cannot verify -> don't penalise
    return fuzz.token_sort_ratio(normalize_name(a), normalize_name(b)) >= threshold


# ---------------------------------------------------------------------------
# Per-document-type field extraction
# ---------------------------------------------------------------------------
START_KW = r"\bfrom\b|\bsince\b|w\.e\.f\.?|commencement|started on|start date|period(?: of \w+)?\s*:"
END_KW = r"\bto\b|\btill\b|\buntil\b|\bupto\b|completion|completed on|end date|as on"
VALID_KW = r"valid\w*|expir\w*"


def extract_fields(text, doc_type, name_method="combined", ocr_fix=True):
    """Return a dict of the fields relevant to `doc_type`."""
    if ocr_fix:
        text = ocr_correct(text)
    f = {"company_name": extract_company_name(text, name_method)}
    if doc_type == "GST":
        m = GSTIN_RE.search(text)
        f["gstin"] = m.group(1) if m else None
    elif doc_type == "PAN":
        # ignore PAN-shaped substrings inside a GSTIN
        m = PAN_RE.search(GSTIN_RE.sub(" ", text))
        f["pan"] = m.group(1) if m else None
    elif doc_type == "MSME":
        m = UDYAM_RE.search(text)
        f["udyam_no"] = m.group(1) if m else None
    elif doc_type == "TURNOVER":
        avg = amount_after(text, r"average", window=80)
        if avg is None:
            vals = [v for _, v in find_amounts(text)][:3]
            avg = round(sum(vals) / len(vals)) if vals else None
        f["avg_turnover"] = avg
    elif doc_type == "EXPERIENCE":
        dates = find_dates(text)
        start = date_after(text, START_KW, 25, dates)
        end = date_after(text, END_KW, 25, dates)
        if start and (not end or end <= start):
            later = [d for _, _, d in dates if d > start]
            end = max(later) if later else None
        f["exp_start"], f["exp_end"] = start, end
        f["exp_years"] = round((end - start).days / 365.25, 2) if start and end else None
    elif doc_type == "EMD":
        f["emd_amount"] = (amount_after(text, r"amount|sum of|not exceeding", 60)
                           or (find_amounts(text) or [(0, None)])[0][1])
        f["valid_until"] = date_after(text, VALID_KW, 40)
    return f
