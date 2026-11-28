"""Unit tests for the rule-based parts of BidGuard.  Run:  pytest -q"""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from entities import (extract_fields, find_amounts, find_dates, is_valid_gstin, names_match,  # noqa: E402
                      normalize_name, ocr_correct)
from rules import MISMATCH, MISSING, COMPLIANT, check_compliance, parse_tender  # noqa: E402


def test_gstin_checksum():
    assert is_valid_gstin("27AAPFU0939F1ZV")
    assert not is_valid_gstin("27AAPFU0939F1ZX")


def test_amount_formats():
    vals = [v for _, v in find_amounts("Rs. 1,25,40,000/- | INR 125.4 Lakh | 43 Lakh (s) | Rs 1.254 Crore")]
    assert vals == [12540000, 12540000, 4300000, 12540000]


def test_date_formats():
    ds = [d for _, _, d in find_dates("05-03-2026, 5th March 2026, March 5, 2026, 05.03.2026")]
    assert ds == [date(2026, 3, 5)] * 4


def test_name_normalisation():
    assert normalize_name("M/s APEX Facility Services Pvt. Ltd.") == "apex facility services"
    assert names_match("Apex Facility Services Private Limited", "APEX FACILITY SERVICES PVT LTD")
    assert not names_match("Apex Facility Services Pvt Ltd", "Vertex Logistics Pvt Ltd")


def test_ocr_correction():
    assert "27AAPFU0939F1ZV" in ocr_correct("GSTIN 27AAPFU0939FlZV")
    assert "05/03/2026" in ocr_correct("dated 0S/03/2O26")
    assert "OUIFR7529I" in ocr_correct("PAN: OUIFR7529I")   # a valid PAN must not be altered


def test_parse_gem_style_tender():
    t = parse_tender("Bid End Date/Time 15-12-2026 15:00:00 Minimum Average Annual Turnover of the bidder "
                     "(For 3 Years) 50 Lakh (s) Years of Past Experience Required for same/similar service "
                     "3 Year (s) MSE Exemption for Years of Experience and Turnover Yes EMD Amount 150000")
    req = {r["type"]: r for r in t["requirements"]}
    assert req["turnover"]["min_amount"] == 5_000_000
    assert req["experience"]["min_years"] == 3
    assert req["emd"]["amount"] == 150000
    assert t["mse_exemption"] and t["bid_end_date"] == date(2026, 12, 15)


def test_experience_extraction():
    f = extract_fields("This is to certify that M/s Apex Infotech Pvt Ltd has executed the work. "
                       "The contract period was from 01-04-2020 to 31-03-2024.", "EXPERIENCE")
    assert f["company_name"] == "Apex Infotech Pvt Ltd" and 3.9 < f["exp_years"] < 4.1


def test_compliance_rules():
    tender = {"bid_end_date": date(2026, 6, 1), "mse_exemption": False,
              "requirements": [{"type": "gst"}, {"type": "turnover", "min_amount": 5_000_000},
                               {"type": "emd", "amount": 100000}, {"type": "experience", "min_years": 3}]}
    docs = [{"type": "GST", "fields": {"company_name": "Apex Ltd", "gstin": "27AAPFU0939F1ZV"}},
            {"type": "TURNOVER", "fields": {"company_name": "Apex Limited", "avg_turnover": 4_000_000}},
            {"type": "EMD", "fields": {"company_name": "Apex Ltd", "emd_amount": 100000,
                                       "valid_until": date(2026, 5, 1)}}]
    status = {r["type"]: r["status"] for r in check_compliance(tender, docs)}
    assert status == {"gst": COMPLIANT, "turnover": MISMATCH, "emd": MISMATCH, "experience": MISSING}
