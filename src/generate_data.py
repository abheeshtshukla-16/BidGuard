"""
Synthetic data generator for BidGuard.

Produces (all labels are known because we generate the data ourselves):
  data/synthetic/docs.csv     - ~1500 bidder documents (text + type + true fields)
                                 used to train/test the document classifier and
                                 to evaluate entity extraction
  data/synthetic/cases/       - ~200 test cases: tender.pdf + bidder/*.pdf
  data/synthetic/cases.jsonl  - ground truth for every case (expected flags)

Faults injected into test cases:
  missing_doc, low_turnover, low_experience, expired_emd, name_mismatch, pan_mismatch
(plus 'clean' cases with no fault).

Usage:  python src/generate_data.py --n-docs 1500 --n-cases 200
"""
import argparse
import csv
import json
import random
import shutil
import string
import textwrap
from datetime import date, timedelta
from pathlib import Path

from faker import Faker
from rapidfuzz import fuzz
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from entities import gstin_checksum, normalize_name
from rules import check_compliance
from templates import BOILERPLATE, DISTRACTORS, DOC_TYPES, HELD_OUT_TEMPLATE, TEMPLATES, TENDER_TEMPLATES

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "synthetic"
GEM_DIR = ROOT / "data" / "gem_tenders"

fake = Faker("en_IN")
R = random.Random()

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
STATES = {"Maharashtra": ("27", "MH"), "Karnataka": ("29", "KR"), "Delhi": ("07", "DL"),
          "Tamil Nadu": ("33", "TN"), "Gujarat": ("24", "GJ"), "Uttar Pradesh": ("09", "UP"),
          "West Bengal": ("19", "WB"), "Telangana": ("36", "TS"), "Rajasthan": ("08", "RJ"),
          "Madhya Pradesh": ("23", "MP"), "Kerala": ("32", "KL"), "Haryana": ("06", "HR")}
PREFIXES = ["Apex", "Zenith", "Sunrise", "Vertex", "Pioneer", "Galaxy", "Unity", "Prime", "Global",
            "Royal", "Silverline", "Bluestar", "Navkar", "Shree Sai", "Om", "Bharat", "Trident",
            "Nimbus", "Orbit", "Sapphire", "Kaveri", "Himalaya", "Lotus", "Everest", "Crescent"]
SURNAMES = ["Sharma", "Verma", "Gupta", "Mehta", "Kapoor", "Reddy", "Iyer", "Nair", "Patel", "Shah",
            "Joshi", "Kulkarni", "Bose", "Banerjee", "Singh", "Malhotra", "Agarwal", "Bansal",
            "Desai", "Pillai", "Rao", "Saxena", "Trivedi", "Mishra", "Pandey", "Sinha", "Menon"]
INDUSTRIES = ["Infotech", "Technologies", "Facility Services", "Security Services", "Engineering Works",
              "Enterprises", "Constructions", "Solutions", "Systems", "Electricals", "Logistics",
              "Consultants", "Hospitality Services", "Infra Projects", "Manpower Services"]
SUFFIXES = {"pvt": ["Private Limited", "Pvt. Ltd.", "Pvt Ltd", "Private Ltd."],
            "ltd": ["Limited", "Ltd."], "llp": ["LLP"]}
CLIENTS = ["Office of the Executive Engineer, CPWD Division II", "Bharat Heavy Electricals Limited",
           "Indian Oil Corporation Limited", "Municipal Corporation of Pune", "AIIMS New Delhi",
           "Office of the Registrar, University of Mysore", "South Central Railway",
           "Directorate of Health Services", "NTPC Limited", "District Collectorate, Nashik",
           "Indian Institute of Technology Madras", "Kendriya Vidyalaya Sangathan"]
WORKS = ["housekeeping and facility management", "security manpower", "annual maintenance of IT hardware",
         "supply and installation of CCTV systems", "catering", "electrical maintenance",
         "data entry and manpower outsourcing", "civil repair works", "transport and vehicle hiring"]
BANKS = ["State Bank of India", "Punjab National Bank", "HDFC Bank Ltd", "ICICI Bank",
         "Bank of Baroda", "Canara Bank", "Union Bank of India", "Axis Bank"]
BUYERS = ["Ministry of Education", "NITI Aayog", "Comptroller and Auditor General of India",
          "Bureau of Indian Standards", "Ministry of Ports, Shipping and Waterways",
          "Indian Institute of Technology Kanpur", "Department of Posts"]
CATEGORIES = ["Facility Management Services", "Manpower Outsourcing Services",
              "Security Manpower Service", "Annual Maintenance Service - Desktops",
              "Cleaning, Sanitation and Disinfection Service", "Hiring of Vehicles"]
DESIGNATIONS = ["Executive Engineer", "Registrar", "Deputy General Manager", "Administrative Officer",
                "Assistant Director", "Chief Manager"]

# Words the extractors rely on; typos are never applied to these.
PROTECTED = {"average", "annual", "turnover", "certify", "certified", "behalf", "towards", "commencement",
             "completion", "completed", "period", "engagement", "registered", "guarantee", "validity",
             "expiry", "exceeding", "enterprise", "taxpayer", "assessee", "contractor", "applicant",
             "principal", "officer", "hereinafter", "having", "amount", "providing", "bidder"}

DATE_FORMATS = ["%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d %B %Y", "%B %d, %Y", "%d %b %Y"]


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def indian_commas(n):
    s = str(int(n))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


def fmt_amount(rs):
    """Render a rupee amount in one of several Indian styles (value is exact)."""
    style = R.randint(0, 4)
    if style == 0:
        return f"Rs. {indian_commas(rs)}/-"
    if style == 1:
        return f"INR {indian_commas(rs)}"
    if style == 2 and rs >= 1e5:
        return f"Rs {rs / 1e5:.2f}".rstrip("0").rstrip(".") + R.choice([" Lakh", " lakhs", " Lacs"])
    if style == 3 and rs >= 1e7:
        return f"Rs. {rs / 1e7:.4f}".rstrip("0").rstrip(".") + R.choice([" Crore", " Cr"])
    return f"Rs. {indian_commas(rs)}"


def fmt_date(d, style=None):
    return d.strftime(style or R.choice(DATE_FORMATS))


def rand_date(start, end):
    return start + timedelta(days=R.randint(0, (end - start).days))


def add_typos(text, rate=0.04, protect=True):
    out = []
    for w in text.split(" "):
        if (len(w) >= 6 and w.isalpha() and w.islower() and not (protect and w in PROTECTED)
                and R.random() < rate):
            i = R.randint(1, len(w) - 2)
            op = R.randint(0, 2)
            if op == 0:
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op == 1:
                w = w[:i] + w[i + 1:]
            else:
                w = w[:i] + w[i] + w[i:]
        out.append(w)
    return " ".join(out)


OCR_CONFUSIONS = {"0": "O", "O": "0", "1": "l", "l": "1", "5": "S", "S": "5", "8": "B", "B": "8"}


def add_ocr_noise(text, rate=0.03):
    """Simulate OCR errors: look-alike character swaps anywhere (IDs, amounts, dates too)."""
    out = []
    for ch in text:
        if ch in OCR_CONFUSIONS and R.random() < rate:
            ch = OCR_CONFUSIONS[ch]
        out.append(ch)
    return "".join(out)


def address():
    return fake.address().replace("\n", ", ")


# ---------------------------------------------------------------------------
# Bidder (company) profile
# ---------------------------------------------------------------------------
def make_base_name(avoid=None):
    while True:
        first = R.choice(PREFIXES + SURNAMES)
        base = f"{first} {R.choice(INDUSTRIES)}"
        if avoid is None or fuzz.token_sort_ratio(normalize_name(base), normalize_name(avoid)) < 60:
            return base


def make_pan(name, kind="C"):
    letters = string.ascii_uppercase
    return ("".join(R.choice(letters) for _ in range(3)) + kind + name[0].upper()
            + f"{R.randint(0, 9999):04d}" + R.choice(letters))


def make_company():
    state = R.choice(list(STATES))
    code, abbr = STATES[state]
    suffix = R.choice(list(SUFFIXES))
    base = make_base_name()
    pan = make_pan(base, "F" if suffix == "llp" else "C")
    g14 = code + pan + "1Z"
    return {
        "base": base, "suffix": suffix, "state": state, "abbr": abbr,
        "pan": pan, "gstin": g14 + gstin_checksum(g14),
        "udyam": f"UDYAM-{abbr}-{R.randint(1, 35):02d}-{R.randint(0, 9999999):07d}",
        "address": address(), "inc_date": rand_date(date(2005, 1, 1), date(2018, 12, 31)),
    }


def render_name(base, suffix):
    name = f"{base} {R.choice(SUFFIXES[suffix])}"
    return name.upper() if R.random() < 0.15 else name


def fy_labels(bid_end):
    y = bid_end.year if bid_end.month >= 4 else bid_end.year - 1
    return [f"{y - 3 + i}-{str(y - 2 + i)[-2:]}" for i in range(3)]


# ---------------------------------------------------------------------------
# Document builders: each returns (text, true_fields)
# ---------------------------------------------------------------------------
def build_doc(doc_type, template_idx, co, ctx, overrides=None, hard=False, ocr=False):
    """ctx holds tender-related values (bid_no, bid_end, required amounts...).
    hard=True adds distractor sentences and drops random lines (classification corpus only).
    ocr=True  adds distractors + OCR look-alike errors + unprotected typos (stress-test cases)."""
    ov = overrides or {}
    name = ov.get("name") or render_name(co["base"], co["suffix"])
    issue = ctx["bid_end"] - timedelta(days=R.randint(5, 60))
    v = {"name": name, "address": co["address"], "state": co["state"], "issue_date": fmt_date(issue),
         "bid_no": ctx["bid_no"], "city": fake.city()}
    fields = {"company_name": name}

    if doc_type == "GST":
        v.update(gstin=co["gstin"], trade_name=co["base"].upper(),
                 constitution={"pvt": "Private Limited Company", "ltd": "Public Limited Company",
                               "llp": "Limited Liability Partnership"}[co["suffix"]],
                 reg_date=fmt_date(rand_date(date(2017, 7, 1), date(2020, 12, 31))))
        fields["gstin"] = co["gstin"]
    elif doc_type == "PAN":
        pan = ov.get("pan") or co["pan"]
        v.update(pan=pan, inc_date=fmt_date(co["inc_date"], "%d/%m/%Y"))
        fields["pan"] = pan
    elif doc_type == "MSME":
        v.update(udyam=co["udyam"], etype=R.choice(["Micro", "Small"]),
                 activity=R.choice(["Services", "Manufacturing"]), nic=f"{R.randint(10000, 99999)}",
                 reg_date=fmt_date(rand_date(date(2020, 7, 1), date(2024, 12, 31))),
                 inc_date=fmt_date(co["inc_date"]))
        fields["udyam_no"] = co["udyam"]
    elif doc_type == "TURNOVER":
        avg = ov.get("avg_turnover") or R.randint(20, 3000) * 100000
        a1 = round(avg * R.uniform(0.75, 1.1) / 1000) * 1000
        a2 = round(avg * R.uniform(0.85, 1.15) / 1000) * 1000
        a3 = 3 * avg - a1 - a2
        fy = fy_labels(ctx["bid_end"])
        v.update(pan=co["pan"], fy1=fy[0], fy2=fy[1], fy3=fy[2], amt1=fmt_amount(a1),
                 amt2=fmt_amount(a2), amt3=fmt_amount(a3), avg=fmt_amount(avg),
                 ca_firm=f"{R.choice(SURNAMES)} {R.choice(['& Associates', 'and Associates', 'Mehra & Partners'])}",
                 ca_name=fake.name(), mno=f"{R.randint(100000, 599999)}",
                 udin=f"{R.randint(10, 26)}{R.randint(100000, 599999)}{''.join(R.choices(string.ascii_uppercase, k=8))}")
        fields["avg_turnover"] = avg
    elif doc_type == "EXPERIENCE":
        years = ov.get("exp_years") or R.uniform(1, 12)
        end = ctx["bid_end"] - timedelta(days=R.randint(10, 300))
        start = end - timedelta(days=round(years * 365.25))
        issue = max(issue, end)
        v.update(issue_date=fmt_date(issue), client=R.choice(CLIENTS), work=R.choice(WORKS),
                 start=fmt_date(start), end=fmt_date(end), value=fmt_amount(R.randint(5, 900) * 100000),
                 ref_no=f"{R.randint(100, 999)}/ADM/{issue.year}", wo_no=f"WO/{R.randint(1000, 9999)}",
                 signatory=fake.name(), designation=R.choice(DESIGNATIONS))
        fields.update(exp_start=start, exp_end=end, exp_years=round((end - start).days / 365.25, 2))
    elif doc_type == "EMD":
        amount = ov.get("emd_amount") or ctx.get("emd") or R.randint(1, 30) * 10000
        valid = ov.get("valid_until") or ctx["bid_end"] + timedelta(days=R.randint(30, 120))
        v.update(bank=R.choice(BANKS), branch=fake.city(), buyer=ctx["buyer"],
                 bg_no=f"{R.choice(['BG', 'EMD', 'TXN'])}{R.randint(10 ** 9, 10 ** 10 - 1)}",
                 amount=fmt_amount(amount), valid_until=fmt_date(valid))
        fields.update(emd_amount=amount, valid_until=valid)

    text = TEMPLATES[doc_type][template_idx].format(**v)
    # noise: 0-2 boilerplate lines + typos
    lines = text.split("\n")
    for _ in range(R.randint(0, 2)):
        bp = R.choice(BOILERPLATE).format(bid_no=ctx["bid_no"], address=co["address"],
                                          domain=co["base"].split()[0].lower() + ".in",
                                          phone=fake.phone_number())
        lines.insert(R.choice([0, len(lines)]), bp)
    if hard or ocr:
        others = [t for t in DISTRACTORS if t != doc_type]
        for _ in range(R.randint(0, 3)):
            lines.insert(R.randint(0, len(lines)), R.choice(DISTRACTORS[R.choice(others)]))
        if hard and R.random() < 0.5:  # simulate a partial / badly scanned copy
            kept = [l for l in lines if R.random() > 0.35]
            lines = kept if len(kept) >= 2 else lines[:2]
            fields["_partial"] = True  # some true fields may have been dropped
    text = add_typos("\n".join(lines), rate=0.08 if hard or ocr else 0.04, protect=not ocr)
    if ocr:
        text = add_ocr_noise(text)
    return text, fields


# ---------------------------------------------------------------------------
# Tender builder
# ---------------------------------------------------------------------------
def make_tender_ctx():
    bid_end = rand_date(date(2026, 1, 15), date(2026, 12, 20))
    ctx = {"bid_no": f"GEM/2026/B/{R.randint(5000000, 8999999)}", "bid_end": bid_end,
           "buyer": R.choice(BUYERS), "mse": R.random() < 0.5, "reqs": [{"type": "gst"}, {"type": "pan"}]}
    if R.random() < 0.85:
        ctx["turnover"] = R.choice([10, 25, 40, 50, 75, 100, 150, 200, 300, 500]) * 100000
        ctx["reqs"].append({"type": "turnover", "min_amount": ctx["turnover"]})
    if R.random() < 0.85:
        ctx["experience"] = R.choice([1, 2, 3, 5, 7])
        ctx["reqs"].append({"type": "experience", "min_years": ctx["experience"]})
    if R.random() < 0.75:
        ctx["emd"] = R.choice([25000, 50000, 100000, 150000, 200000, 300000])
        ctx["reqs"].append({"type": "emd", "amount": ctx["emd"]})
    return ctx


def tender_text(ctx):
    ti = R.randint(0, len(TENDER_TEMPLATES) - 1)
    t, y, e = ctx.get("turnover"), ctx.get("experience"), ctx.get("emd")
    v = {"bid_no": ctx["bid_no"], "bid_start": fmt_date(ctx["bid_end"] - timedelta(days=21), "%d-%m-%Y"),
         "bid_end": fmt_date(ctx["bid_end"], "%d-%m-%Y"), "ministry": "Ministry of Finance",
         "org": ctx["buyer"], "category": R.choice(CATEGORIES), "mse": "Yes" if ctx["mse"] else "No",
         "turnover_line": f"Minimum Average Annual Turnover of the bidder (For 3 Years) {t / 1e5:g} Lakh (s)" if t else "",
         "experience_line": f"Years of Past Experience Required for same/similar service {y} Year (s)" if y else "",
         "emd_line": f"Advisory Bank State Bank of India\nEMD Amount {e}" if e else "Required No",
         "turnover_prose": R.choice([
             "c) The bidder should have a minimum average annual turnover of {a} during the last three financial years.",
             "2. Minimum average annual financial turnover of {a} in the last 3 financial years, certified by a Chartered Accountant.",
         ]).format(a=fmt_amount(t)) if t else "",
         "experience_prose": R.choice([
             "d) The bidder should have at least {y} years of experience in providing similar services.",
             "3. Minimum {y} years of relevant experience in similar works (experience certificates to be enclosed).",
             "3. The bidder must have experience of at least {y} years in similar services.",
         ]).format(y=y) if y else "",
         "emd_prose": (R.choice([
             "e) Earnest Money Deposit (EMD) of {a} in the form of Bank Guarantee, valid at least up to the bid end date.",
             "4. EMD of {a} to be submitted through bank guarantee or online payment.",
         ]).format(a=fmt_amount(e)) if e else "e) No EMD is required for this bid."),
         "mse_prose": ("f) Micro and Small Enterprises (MSEs) registered under Udyam are exempted from the turnover, "
                       "experience and EMD criteria on submission of a valid Udyam certificate."
                       if ctx["mse"] else "f) No relaxation in eligibility criteria is available."),
         }
    text = TENDER_TEMPLATES[ti].format(**v)
    return "\n".join(l for l in text.split("\n") if l.strip())


# ---------------------------------------------------------------------------
# PDF rendering
# ---------------------------------------------------------------------------
def write_pdf(text, path):
    c = canvas.Canvas(str(path), pagesize=A4)
    width, height = A4
    y = height - 60
    for i, para in enumerate(text.split("\n")):
        c.setFont("Helvetica-Bold" if i == 0 else "Helvetica", 11 if i == 0 else 10)
        for line in textwrap.wrap(para, 95) or [""]:
            if y < 50:
                c.showPage()
                y = height - 60
                c.setFont("Helvetica", 10)
            c.drawString(50, y, line)
            y -= 15
    c.save()


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------
FAULTS = ["clean", "clean", "missing_doc", "low_turnover", "low_experience", "expired_emd",
          "name_mismatch", "pan_mismatch"]


def jsonable(x):
    if isinstance(x, date):
        return x.isoformat()
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [jsonable(v) for v in x]
    return x


def build_case(case_id, ctx, tender_txt, source, ocr=False):
    req_types = [r["type"] for r in ctx["reqs"]]
    options = ["clean", "clean", "missing_doc", "name_mismatch", "pan_mismatch"]
    options += ["low_turnover"] * ("turnover" in req_types) + ["low_experience"] * ("experience" in req_types)
    options += ["expired_emd"] * ("emd" in req_types)
    fault = R.choice(options)
    has_msme = R.random() < (0.1 if fault.startswith(("low_", "expired")) else 0.3)

    co = make_company()
    pack = ["GST", "PAN"] + [t.upper() for t in req_types if t in ("turnover", "experience", "emd")]
    if has_msme:
        pack.append("MSME")
    overrides = {t: {} for t in pack}
    target = None
    if fault == "missing_doc":
        target = R.choice(pack[:-1] if has_msme else pack)
        pack.remove(target)
    elif fault == "low_turnover":
        overrides["TURNOVER"]["avg_turnover"] = round(ctx["turnover"] * R.uniform(0.3, 0.85) / 1000) * 1000
    elif fault == "low_experience":
        overrides["EXPERIENCE"]["exp_years"] = max(0.3, ctx["experience"] - R.uniform(0.6, 3))
    elif fault == "expired_emd":
        overrides["EMD"]["valid_until"] = ctx["bid_end"] - timedelta(days=R.randint(5, 90))
    elif fault == "name_mismatch":
        target = R.choice([t for t in pack if t not in ("GST", "MSME")])
        overrides[target]["name"] = render_name(make_base_name(avoid=co["base"]), co["suffix"])
    elif fault == "pan_mismatch":
        overrides["PAN"]["pan"] = make_pan(co["base"])

    # clean values must clearly pass the thresholds
    if "TURNOVER" in overrides:
        overrides["TURNOVER"].setdefault("avg_turnover", round(ctx["turnover"] * R.uniform(1.15, 4) / 1000) * 1000)
    if "EXPERIENCE" in overrides:
        overrides["EXPERIENCE"].setdefault("exp_years", ctx["experience"] + R.uniform(0.6, 6))

    case_dir = OUT / "cases" / case_id
    (case_dir / "bidder").mkdir(parents=True, exist_ok=True)
    write_pdf(tender_txt, case_dir / "tender.pdf")

    R.shuffle(pack)
    docs = []
    for i, dt in enumerate(pack, 1):
        text, fields = build_doc(dt, HELD_OUT_TEMPLATE, co, ctx, overrides.get(dt), ocr=ocr)
        fname = f"document_{i}.pdf"
        write_pdf(text, case_dir / "bidder" / fname)
        docs.append({"file": fname, "type": dt, "fields": fields})

    true_tender = {"bid_end_date": ctx["bid_end"], "mse_exemption": ctx["mse"], "requirements": ctx["reqs"]}
    expected = check_compliance(true_tender, docs)
    return {"case_id": case_id, "source": source, "fault": fault, "fault_target": target,
            "has_msme": has_msme, "tender": jsonable(true_tender), "docs": jsonable(docs),
            "expected": [{"type": e["type"], "status": e["status"], "reason": e["reason"]} for e in expected]}


def gem_contexts():
    """Contexts built from the hand-verified values of the real GeM tender PDFs."""
    path = GEM_DIR / "expected.json"
    if not path.exists():
        return []
    out = []
    for fname, e in json.loads(path.read_text()).items():
        if fname.startswith("_") or not (GEM_DIR / fname).exists():
            continue
        ctx = {"bid_no": "GEM/real", "bid_end": date.fromisoformat(e["bid_end_date"]), "buyer": "Buyer",
               "mse": e["mse_exemption"], "reqs": [], "pdf": GEM_DIR / fname}
        if e["turnover"]:
            ctx["turnover"] = e["turnover"]
            ctx["reqs"].append({"type": "turnover", "min_amount": e["turnover"]})
        if e["experience"]:
            ctx["experience"] = e["experience"]
            ctx["reqs"].append({"type": "experience", "min_years": e["experience"]})
        if e["emd"]:
            ctx["emd"] = e["emd"]
            ctx["reqs"].append({"type": "emd", "amount": e["emd"]})
        out.append(ctx)
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-docs", type=int, default=1500)
    ap.add_argument("--n-cases", type=int, default=200)
    ap.add_argument("--n-noisy", type=int, default=100, help="extra OCR-noise stress-test cases")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    R.seed(args.seed)
    Faker.seed(args.seed)

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    # 1) document corpus for the classifier + entity evaluation
    with open(OUT / "docs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "doc_type", "template", "split", "text", "fields"])
        for i in range(args.n_docs):
            dt = DOC_TYPES[i % len(DOC_TYPES)]
            ti = R.randint(0, len(TEMPLATES[dt]) - 1)
            text, fields = build_doc(dt, ti, make_company(), make_tender_ctx(), hard=True)
            split = "test" if ti == HELD_OUT_TEMPLATE else "train"
            w.writerow([f"d{i:05d}", dt, ti, split, text, json.dumps(jsonable(fields))])
    print(f"wrote {args.n_docs} documents -> {OUT / 'docs.csv'}")

    # 2) end-to-end test cases (synthetic tenders + real GeM tenders)
    with open(OUT / "cases.jsonl", "w", encoding="utf-8") as fh:
        for i in range(args.n_cases):
            ctx = make_tender_ctx()
            fh.write(json.dumps(build_case(f"case_{i:03d}", ctx, tender_text(ctx), "synthetic")) + "\n")
        for j, ctx in enumerate(gem_contexts()):
            case = build_case(f"gem_{j:02d}", ctx, "", "real_gem")
            shutil.copy(ctx["pdf"], OUT / "cases" / case["case_id"] / "tender.pdf")
            case["tender_file"] = ctx["pdf"].name
            fh.write(json.dumps(case) + "\n")
        for i in range(args.n_noisy):
            ctx = make_tender_ctx()
            fh.write(json.dumps(build_case(f"noisy_{i:03d}", ctx, tender_text(ctx), "ocr_noise", ocr=True)) + "\n")
    print(f"wrote {args.n_cases} synthetic + real-GeM + {args.n_noisy} OCR-noise cases -> {OUT / 'cases'}")


if __name__ == "__main__":
    main()
