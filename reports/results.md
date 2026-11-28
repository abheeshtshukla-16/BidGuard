# BidGuard - Evaluation Results

## 1. Document classification (TF-IDF + classic models, held-out template)

| model | accuracy | macro_f1 |
|---|---|---|
| Naive Bayes | 0.9796 | 0.9798 |
| Logistic Regression | 0.9796 | 0.9802 |
| Linear SVM | 0.9847 | 0.985 |

Best: **Linear SVM**

![confusion matrix](confusion_matrix.png)

![learning curve](learning_curve.png)

## 2. Tender clause parsing

### A1. Real GeM tender PDFs (6 documents, hand-verified)

| field | correct | accuracy |
|---|---|---|
| turnover | 6/6 | 100.0% |
| experience | 6/6 | 100.0% |
| emd | 6/6 | 100.0% |
| mse_exemption | 6/6 | 100.0% |
| bid_end_date | 6/6 | 100.0% |

### A2. Synthetic tenders (200 PDFs, 3 layouts)

| field | correct | accuracy |
|---|---|---|
| turnover | 200/200 | 100.0% |
| experience | 200/200 | 100.0% |
| emd | 200/200 | 100.0% |
| mse_exemption | 200/200 | 100.0% |
| bid_end_date | 200/200 | 100.0% |
| exact requirement set | 200/200 | 100.0% |

## 3. Entity extraction

Evaluated on 746 documents (all 4 templates, docs with dropped lines excluded).

### B1. Field-level accuracy

| field | n | accuracy |
|---|---|---|
| company_name | 746 | 97.6% |
| emd_amount | 132 | 100.0% |
| valid_until | 132 | 100.0% |
| udyam_no | 128 | 100.0% |
| pan | 120 | 100.0% |
| avg_turnover | 113 | 100.0% |
| gstin | 137 | 100.0% |
| exp_years | 116 | 100.0% |

### B2. Company-name extraction: rules vs. spaCy

| method | accuracy |
|---|---|
| Regex / label rules only | 85.4% |
| spaCy NER only (en_core_web_sm) | 47.2% |
| Combined (rules, then spaCy fallback) | 97.6% |

## 4. End-to-end compliance flags (main result)

Test cases use the held-out document template, light typos, and either a synthetic tender
(3 layouts) or one of the 6 real GeM tender PDFs.

Document-type accuracy inside test cases: **100.0%** (912/912 PDFs, held-out template)

**Overall requirement-flag accuracy: 100.0%** over 895 requirement checks

### C1. By test set

| test set | cases | requirement-flag accuracy | case exact-match | eligible / not-eligible verdict |
|---|---|---|---|---|
| synthetic | 200 | 100.0% | 100.0% | 100.0% |
| real_gem | 6 | 100.0% | 100.0% | 100.0% |

### C2. Per-flag precision / recall

| flag | precision | recall | F1 | support |
|---|---|---|---|---|
| COMPLIANT | 1.000 | 1.000 | 1.000 | 730 |
| MISSING | 1.000 | 1.000 | 1.000 | 27 |
| MISMATCH | 1.000 | 1.000 | 1.000 | 138 |

### C3. Detection rate per injected fault

| fault injected | cases | correctly flagged |
|---|---|---|
| clean (no false alarm) | 37 | 100.0% |
| expired_emd | 26 | 100.0% |
| low_experience | 28 | 100.0% |
| low_turnover | 30 | 100.0% |
| missing_doc | 27 | 100.0% |
| name_mismatch | 25 | 100.0% |
| pan_mismatch | 29 | 100.0% |

![compliance confusion matrix](compliance_confusion_clean.png)

### C4. Failure examples

_No failures._

## 5. Stress test: OCR-style noise (100 cases)

Same kind of cases, but documents contain OCR look-alike errors (0/O, 1/l, 5/S, 8/B) anywhere -
including inside GSTIN / PAN / amounts / dates - plus unprotected typos and distractor sentences.
This shows how the rule-based extractors degrade on poor scans, and how much a simple
OCR-correction step (look-alike character fixing + GSTIN checksum) recovers.

### Ablation: requirement-flag accuracy with / without OCR correction

| test set | without OCR correction | with OCR correction |
|---|---|---|
| clean cases | 100.0% | 100.0% |
| OCR-noise cases | 84.7% | 93.6% |

### Results with OCR correction

Document-type accuracy inside test cases: **100.0%** (449/449 PDFs, held-out template)

**Overall requirement-flag accuracy: 93.6%** over 437 requirement checks

### C1. By test set

| test set | cases | requirement-flag accuracy | case exact-match | eligible / not-eligible verdict |
|---|---|---|---|---|
| ocr_noise | 100 | 93.6% | 85.0% | 94.0% |

### C2. Per-flag precision / recall

| flag | precision | recall | F1 | support |
|---|---|---|---|---|
| COMPLIANT | 1.000 | 0.925 | 0.961 | 373 |
| MISSING | 1.000 | 1.000 | 1.000 | 13 |
| MISMATCH | 0.646 | 1.000 | 0.785 | 51 |

### C3. Detection rate per injected fault

| fault injected | cases | correctly flagged |
|---|---|---|
| clean (no false alarm) | 32 | 81.2% |
| expired_emd | 15 | 100.0% |
| low_experience | 11 | 100.0% |
| low_turnover | 8 | 100.0% |
| missing_doc | 13 | 100.0% |
| name_mismatch | 9 | 100.0% |
| pan_mismatch | 8 | 100.0% |

![compliance confusion matrix](compliance_confusion_ocr_noise.png)

### C4. Failure examples

| case | requirement | expected | predicted | pipeline reason |
|---|---|---|---|---|
| noisy_010 | emd | COMPLIANT | MISMATCH | Name on document 'MEHTA SYSTEMS LLP towardds Earnest Money' does not match bidder 'Mehta S |
| noisy_019 | experience | COMPLIANT | MISMATCH | Name on document 'Pandey Facility 5ervices Pvt Ltd' does not match bidder 'Pandey Facility |
| noisy_039 | pan | COMPLIANT | MISMATCH | Name on document 'Verma Hospitality 5ervices LLP' does not match bidder 'Verma Hospita1ity |
| noisy_041 | emd | COMPLIANT | MISMATCH | Name on document 'Verma Systems Limited towwards Earnest Money' does not match bidder 'Ver |
| noisy_042 | pan | COMPLIANT | MISMATCH | Name on document 'Everest Technologies LLP' does not match bidder 'Limited Liability Partn |
| noisy_042 | turnover | COMPLIANT | MISMATCH | Name on document 'Everest Technologies LLP' does not match bidder 'Limited Liability Partn |
| noisy_042 | experience | COMPLIANT | MISMATCH | Name on document 'Everest Technologies LLP' does not match bidder 'Limited Liability Partn |
| noisy_042 | emd | COMPLIANT | MISMATCH | Name on document 'EVEREST TECHNOLOGIES LLP' does not match bidder 'Limited Liability Partn |
| noisy_048 | pan | COMPLIANT | MISMATCH | Name on document 'Kapoor Constructions LLP' does not match bidder 'Limited Liability Partn |
| noisy_048 | turnover | COMPLIANT | MISMATCH | Name on document 'Kapoor Constructions LLP' does not match bidder 'Limited Liability Partn |
| noisy_048 | experience | COMPLIANT | MISMATCH | Name on document 'KAPOOR CONSTRUCTIONS LLP' does not match bidder 'Limited Liability Partn |
| noisy_051 | emd | COMPLIANT | MISMATCH | Name on document 'Singh Electricals LLP towwards Earnest Money' does not match bidder 'Sin |
