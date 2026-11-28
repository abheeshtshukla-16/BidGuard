<div align="center">

# 🛡️ BidGuard

### An NLP pipeline that checks e-procurement bids for compliance automatically

*Upload a tender and a bidder's documents. BidGuard reads both and marks every eligibility requirement as*
**✅ Compliant**, **❌ Missing** or **⚠️ Mismatch**, *and shows the reason and the evidence for each one.*

![Python](https://img.shields.io/badge/Python-3.10%20--%203.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?logo=scikitlearn&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-3.8-09A3D5?logo=spacy&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40-FF4B4B?logo=streamlit&logoColor=white)
![HuggingFace](https://img.shields.io/badge/DistilBERT-optional-FFD21E?logo=huggingface&logoColor=black)

</div>

---

## 📌 The problem

Government tenders, such as those on India's **GeM** (Government e-Marketplace) portal, list eligibility conditions:
a minimum turnover, a number of years of experience, an Earnest Money Deposit (EMD), and GST and PAN registration.
Bidders upload a set of PDFs as proof. Today, officials check every bid against every clause by hand, which is slow
and easy to get wrong.

**BidGuard automates that check.** It parses the tender's clauses, works out what each bidder document is, pulls out
the values that matter (GSTIN, PAN, turnover, dates, amounts, company name) and applies the eligibility rules.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    T[📄 Tender PDF] --> E1
    B[📁 Bidder PDFs] --> E2

    subgraph S1 [1 · Text extraction]
      E1[pdfplumber + cleaning]
      E2[pdfplumber + cleaning]
    end

    E1 --> P[Tender clause parser<br/><i>regex + keyword rules</i>]
    P --> R[(Requirements<br/>turnover ≥ X · exp ≥ N yrs<br/>EMD · GST · PAN · MSE)]

    E2 --> C[2 · Document classifier<br/><i>TF-IDF + Linear SVM<br/>or DistilBERT</i>]
    C --> N[3 · Entity extraction<br/><i>regex + spaCy NER<br/>+ OCR correction</i>]

    R --> K{4 · Compliance<br/>rule engine}
    N --> K
    K --> O[📊 Report<br/>✅ ❌ ⚠️ + evidence]
    O --> UI[🖥️ Streamlit UI]
```

| # | Stage | What it does | Technique | File |
|---|---|---|---|---|
| 1 | **Text extraction** | Turns PDF/TXT into clean text, removing glyph codes and Hindi text from GeM PDFs | `pdfplumber` + regex cleaning | [`src/extract_text.py`](src/extract_text.py) |
| 2 | **Document classification** | Labels each bidder file as one of 6 types: `GST · PAN · TURNOVER · EXPERIENCE · EMD · MSME` | TF-IDF (word 1–2 grams), comparing **Naive Bayes / Logistic Regression / Linear SVM**; optional fine-tuned **DistilBERT** | [`src/classifier.py`](src/classifier.py) |
| 3 | **Entity extraction** | Pulls out GSTIN (with the official mod-36 checksum), PAN, Udyam no., dates, ₹ amounts (lakh/crore) and the company name | **Regex** for fixed-format fields, **spaCy NER** as a fallback for names, **OCR look-alike correction** (0/O, 1/l, 5/S, 8/B) | [`src/entities.py`](src/entities.py) |
| 4 | **Tender parsing + rules** | Reads the requirements from the tender, then checks: Is the document present? Is the threshold met? Is the EMD still valid? Do the names match across documents (fuzzy match)? Does the PAN match the GSTIN? Does an MSE exemption apply? | Rule engine + `rapidfuzz` | [`src/rules.py`](src/rules.py) |
| — | **Orchestration** | Runs stages 1–4 from start to finish | — | [`src/pipeline.py`](src/pipeline.py) |
| — | **UI** | Lets you pick a sample case or upload your own files, then shows the colour-coded report | Streamlit | [`app.py`](app.py) |

---

## 🚀 Quick start

```bash
git clone https://github.com/abheeshtshukla-16/BidGuard.git
cd BidGuard
python3 -m venv .venv && source .venv/bin/activate     # Python 3.10 – 3.12
pip install -r requirements.txt
python -m spacy download en_core_web_sm

python src/generate_data.py      # 1. synthetic documents + test cases   (~5 s)
python src/classifier.py         # 2. train and compare NB / LR / SVM    (~30 s)
python src/evaluate.py           # 3. all metrics -> reports/results.md  (~1 min)
streamlit run app.py             # 4. launch the web UI
pytest -q                        # unit tests
```

> The repo already includes the generated data and a trained model (`models/doc_classifier.joblib`), so you can
> run `streamlit run app.py` straight after installing.

To run one case from the command line:

```bash
python src/pipeline.py data/synthetic/cases/gem_01
```

---

## 🤖 Optional: fine-tuned DistilBERT (Google Colab)

`colab/train_distilbert.py` fine-tunes `distilbert-base-uncased` on **the same train / held-out split** as the TF-IDF
models, so you can compare the results directly.

1. In Colab, go to **Runtime → Change runtime type → T4 GPU**
2. Upload `colab/train_distilbert.py` and `data/synthetic/docs.csv`
3. Run `!python train_distilbert.py` (about 5–10 min, or about 1 min with `--no-curve`)
4. Download `bidguard_distilbert.zip` and unzip it into `models/`
5. Run `pip install -r requirements-bert.txt` and then `python src/evaluate.py`. DistilBERT is added to the results,
   and the UI gets a *"DistilBERT (fine-tuned)"* option.

---

## 🗂️ Data

There is no public dataset of bidder submissions, because GST certificates, PANs and financial statements are
confidential. BidGuard uses two kinds of data instead:

**1. Real public GeM tenders.** These are 6 bid PDFs published by NITI Aayog, CAG, IIT Kanpur, SBI, BIS and the Ministry of Shipping.
Their eligibility values were checked by hand and stored in [`data/gem_tenders/expected.json`](data/gem_tenders/expected.json).

**2. Synthetic bidder documents that we generated ourselves.** [`src/generate_data.py`](src/generate_data.py) fills 4 templates per
document type with fake Indian company data (Faker `en_IN`, with GSTINs and PANs in a valid format) and renders them as PDFs.
- 🔒 **Held-out template:** template #4 of each type is never used in training, so the test measures how well the
  classifier handles wording it has not seen.
- 🌪️ **Noise:** typos, boilerplate, distractor sentences, dropped lines, and mixed formats for amounts and dates
  (`Rs. 1,25,40,000/-`, `125.4 Lakh`, `1.254 Crore`, `5th March 2026`).
- 💉 **Injected faults:** a missing document, turnover below the threshold, too little experience, an expired EMD, a name mismatch, and a PAN that doesn't match the GSTIN.

| Set | Size |
|---|---|
| Classification corpus (`docs.csv`) | 1,500 docs (≈1,100 train / ≈400 held-out test) |
| End-to-end cases | 200 synthetic tenders + 6 real GeM tenders |
| OCR stress test | 100 cases with OCR look-alike errors |

---

## 📊 Results

Full report: [`reports/results.md`](reports/results.md)

### Document classification (held-out template)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Naive Bayes | 97.96% | 0.980 |
| Logistic Regression | 97.96% | 0.980 |
| **Linear SVM** | **98.47%** | **0.985** |

The models differ most when there is little training data. With **5 documents per class**, macro-F1 is SVM 0.87, LR 0.84 and NB 0.78.

<p align="center">
  <img src="reports/confusion_matrix.png" width="45%" alt="Confusion matrix"/>
  <img src="reports/learning_curve.png" width="45%" alt="Learning curve"/>
</p>

### Tender parsing and entity extraction

- **Tender parsing:** all 5 fields were correct on all **6 real GeM PDFs** and all **200 synthetic tenders**.
- **Company-name extraction:** regex alone 85.4%, spaCy NER alone 47.2%, **both combined 97.6%**.

### End-to-end compliance flags

| Test set | Requirement-flag accuracy |
|---|---|
| Clean (206 cases, 895 checks) | 100% |
| OCR noise, *without* OCR correction | 84.7% |
| OCR noise, **with OCR correction** | **93.6%** |

> ℹ️ 100% on the clean cases is expected, because the documents come from templates. The more informative numbers are the
> held-out-template classification, the learning curve, the parsing of real GeM tenders and the OCR stress test.

---

## 📁 Project structure

```
BidGuard/
├── app.py                    # Streamlit UI
├── src/
│   ├── extract_text.py       # stage 1: PDF/TXT → clean text
│   ├── classifier.py         # stage 2: TF-IDF + NB/LR/SVM (+ DistilBERT wrapper)
│   ├── entities.py           # stage 3: regex + spaCy NER + OCR correction
│   ├── rules.py              # stage 4: tender parsing + compliance rules
│   ├── pipeline.py           # end-to-end orchestration
│   ├── templates.py          # document / tender templates
│   ├── generate_data.py      # synthetic data + test cases
│   └── evaluate.py           # all metrics → reports/
├── colab/train_distilbert.py # optional transformer fine-tuning
├── data/
│   ├── gem_tenders/          # real GeM PDFs + expected.json
│   └── synthetic/            # docs.csv, cases.jsonl, cases/*
├── models/                   # trained classifier
├── reports/                  # results.md, confusion matrices, learning curve
└── tests/                    # pytest unit tests
```

---

## ⚠️ Limitations and future work

- The bidder documents are synthetic. Real scanned documents would need an OCR engine, such as Tesseract, at the start of the pipeline.
- Only 5 requirement types are covered (GST, PAN, turnover, experience, EMD), plus the MSE exemption.
- The tender parser is rule-based. A natural next step is a learned clause classifier.
- Typos inside keywords (e.g. *"towardds"*) can still break name extraction (see the failure table in `reports/results.md`).

---

<div align="center">

Made by **Abheesht Shukla**

</div>
