"""
Text templates for the synthetic bidder documents.

Each document type has 4 templates with different wording and layout.
Template index 3 (the last one) is HELD OUT: it is never used for training
the classifier, only for testing, so test documents look "new" to the model.
"""

DOC_TYPES = ["GST", "PAN", "TURNOVER", "EXPERIENCE", "EMD", "MSME"]
HELD_OUT_TEMPLATE = 3

TEMPLATES = {
    # ------------------------------------------------------------------ GST
    "GST": [
        """Government of India
Form GST REG-06
[See Rule 10(1)]
Registration Certificate
Registration Number: {gstin}
1. Legal Name: {name}
2. Trade Name, if any: {trade_name}
3. Constitution of Business: {constitution}
4. Address of Principal Place of Business: {address}
5. Date of Liability: {reg_date}
6. Period of Validity: From {reg_date} To Not Applicable
7. Type of Registration: Regular
8. Particulars of Approving Authority: Goods and Services Tax Network
Date of issue of Certificate: {issue_date}
Note: The registration certificate is required to be prominently displayed at all places of business in the State.""",
        """GOODS AND SERVICES TAX - CERTIFICATE OF REGISTRATION
GSTIN: {gstin}
Legal Name of Business: {name}
Trade Name: {trade_name}
Business Constitution: {constitution}
Principal Place of Business: {address}
Registration Type: Regular    Date of Registration: {reg_date}
This certificate is issued under the Central Goods and Services Tax Act, 2017 and the {state} Goods and Services Tax Act, 2017.
Digitally signed by Goods and Services Tax Network. Date: {issue_date}""",
        """Registration Details - GST Common Portal
The taxpayer {name} is registered under GST with Goods and Services Tax Identification Number {gstin} with effect from {reg_date}.
Status of registration: Active
Taxpayer type: Regular
Jurisdiction: State - {state}
Constitution: {constitution}
Generated on {issue_date} from the GST common portal.""",
        """Form GST REG-06 - Registration Certificate (Self attested copy)
Name of the taxpayer as per PAN: {name}
GST Identification No. - {gstin}
Kind of business: {constitution}
Address: {address}
Registered w.e.f. {reg_date} under the CGST Act, 2017.
Issued by the jurisdictional Goods and Services Tax officer on {issue_date}.""",
    ],
    # ------------------------------------------------------------------ PAN
    "PAN": [
        """INCOME TAX DEPARTMENT      GOVT. OF INDIA
Permanent Account Number Card
{pan}
Name
{name}
Date of Incorporation/Formation
{inc_date}
Signature""",
        """e-PAN Card / Permanent Account Number
Issued by Income Tax Department, Government of India
PAN: {pan}
Name: {name}
Date of Incorporation: {inc_date}
This is an electronically generated e-PAN based on the information furnished in the PAN application.""",
        """Notice of allotment of Permanent Account Number
To, The Principal Officer, {name}, {address}
Dear Taxpayer, we are pleased to inform you that Permanent Account Number {pan} has been allotted to you.
Please quote this PAN in all your correspondence with the Income Tax Department.
Date of allotment: {issue_date}""",
        """Copy of PAN Card (self attested)
Permanent Account No.: {pan}
Name of Assessee - {name}
Date of Incorporation/Formation - {inc_date}
Govt. of India, Income Tax Department""",
    ],
    # ------------------------------------------------------------- TURNOVER
    "TURNOVER": [
        """TO WHOM IT MAY CONCERN
CERTIFICATE OF ANNUAL TURNOVER
This is to certify that M/s {name}, having PAN {pan}, has achieved the following turnover as per audited financial statements:
Financial Year {fy1}: {amt1}
Financial Year {fy2}: {amt2}
Financial Year {fy3}: {amt3}
Average Annual Turnover: {avg}
For {ca_firm}
Chartered Accountants
CA {ca_name}, Partner, Membership No. {mno}
UDIN: {udin}
Place: {city}  Date: {issue_date}""",
        """Statement of Turnover (Certified by Chartered Accountant)
Name of the Bidder: {name}
Sl.  Financial Year   Turnover
1    {fy1}    {amt1}
2    {fy2}    {amt2}
3    {fy3}    {amt3}
We have verified the books of accounts of the above firm and certify that the above figures are true and correct.
{ca_firm}, Chartered Accountants
({ca_name}) M. No. {mno}  UDIN {udin}
Date: {issue_date}""",
        """Auditor's certificate on financial turnover
We, {ca_firm}, have examined the audited balance sheets and profit and loss accounts of {name} for the last three financial years.
Based on our examination, the turnover of the company was {amt1} in {fy1}, {amt2} in {fy2} and {amt3} in {fy3}.
The average annual turnover for the said three years works out to {avg}.
{ca_name}, Partner (M. No. {mno})  UDIN: {udin}  Date: {issue_date}""",
        """Certificate from Statutory Auditor regarding Turnover
Bidder: {name}
It is certified that the annual turnover of the bidder from operations during the last three financial years is as under:
{fy1} - {amt1}
{fy2} - {amt2}
{fy3} - {amt3}
Average turnover of last three years - {avg}
(Signature and seal of Chartered Accountant) {ca_name}, {ca_firm}, Membership No. {mno}, UDIN {udin}, dated {issue_date}""",
    ],
    # ----------------------------------------------------------- EXPERIENCE
    "EXPERIENCE": [
        """{client}
No. {ref_no}    Date: {issue_date}
EXPERIENCE CERTIFICATE
This is to certify that M/s {name} has satisfactorily executed the work of {work} for this office under Work Order No. {wo_no}.
The contract period was from {start} to {end} and the total contract value was {value}.
The performance of the agency was found to be satisfactory. This certificate is issued on the request of the agency for bidding purpose.
({signatory})
{designation}, {client}""",
        """COMPLETION CERTIFICATE
Name of Contractor: {name}
Name of Work: {work}
Work Order No.: {wo_no}
Date of Commencement: {start}
Date of Completion: {end}
Contract Value: {value}
Quality of work: Good
Certified that the above work has been completed by the contractor to our entire satisfaction.
{signatory}, {designation}
{client}    Dated {issue_date}""",
        """To Whom It May Concern
We hereby certify that {name} has been providing {work} services to {client} since {start} and the services are continuing satisfactorily as on {end}.
The annual value of the contract is {value}.
For {client}
{signatory} ({designation})""",
        """Performance Certificate
Issued to: {name}
Client organisation: {client}
Nature of work: {work}
Period of engagement: {start} till {end}
Value of work executed: {value}
The services rendered by the above firm were found satisfactory.
Date: {issue_date}   Signed: {signatory}, {designation}""",
    ],
    # ------------------------------------------------------------------ EMD
    "EMD": [
        """{bank}, {branch} Branch
BANK GUARANTEE FOR EARNEST MONEY DEPOSIT
BG No.: {bg_no}   Date: {issue_date}
To: {buyer}
Whereas M/s {name} (hereinafter called the Bidder) has submitted its bid for GeM Bid No. {bid_no},
we, {bank}, hereby irrevocably undertake to pay the Buyer an amount not exceeding {amount} on first written demand.
This guarantee shall remain valid up to {valid_until}.
For {bank}, Authorised Signatory""",
        """EMD PAYMENT RECEIPT
Transaction Reference: {bg_no}
Bid Number: {bid_no}
Bidder Name: {name}
EMD Amount: {amount}
Paid to: {buyer}
Mode: Online (NEFT/RTGS) through {bank}
Payment Date: {issue_date}
Refund/Validity Date: {valid_until}""",
        """Earnest Money Deposit - Bank Guarantee
Applicant: {name}
Beneficiary: {buyer}
Issuing Bank: {bank}
Guarantee Number: {bg_no}
Guarantee Amount: {amount}
Date of Issue: {issue_date}
Expiry Date: {valid_until}
Claim Period: 30 days beyond expiry""",
        """Form of Bid Security (Bank Guarantee)
Ref: {bid_no}
KNOW ALL MEN by these presents that we {bank} having our office at {branch} are bound unto {buyer} in the sum of {amount} for which payment will truly be made.
This bank guarantee is furnished on behalf of {name} towards Earnest Money for the above bid.
Dated {issue_date}. This guarantee is valid till {valid_until}.
BG No. {bg_no}""",
    ],
    # ----------------------------------------------------------------- MSME
    "MSME": [
        """Government of India, Ministry of Micro, Small and Medium Enterprises
UDYAM REGISTRATION CERTIFICATE
UDYAM REGISTRATION NUMBER: {udyam}
NAME OF ENTERPRISE: {name}
TYPE OF ENTERPRISE: {etype}
MAJOR ACTIVITY: {activity}
DATE OF UDYAM REGISTRATION: {reg_date}
OFFICIAL ADDRESS OF ENTERPRISE: {address}
NATIONAL INDUSTRY CLASSIFICATION CODE: {nic}
Disclaimer: This is computer generated statement, no signature required.""",
        """Udyam Registration Certificate
Udyam Registration Number - {udyam}
Name of Enterprise - {name}
Classification: {etype} Enterprise ({activity})
Date of Incorporation: {inc_date}   Date of Registration: {reg_date}
Issued by Ministry of MSME, Government of India""",
        """MSME Certificate (Udyam)
The enterprise {name} has been registered as a {etype} enterprise under the MSMED Act, 2006 with registration number {udyam} on {reg_date}.
Major activity: {activity}. Location: {state}.""",
        """Copy of Udyam Registration (self certified)
Enterprise name: {name}
Registration No. {udyam}
Category: {etype}; Activity: {activity}
Registered on {reg_date} on the Udyam portal of the Ministry of Micro, Small & Medium Enterprises.""",
    ],
}

# Generic lines that can appear on any document (adds realistic noise and
# stops the classifier from relying on document length / layout alone).
BOILERPLATE = [
    "Page 1 of 1",
    "Self attested copy",
    "Submitted for GeM Bid No. {bid_no}",
    "Scanned copy - original available for verification",
    "Email: contact@{domain}  Phone: {phone}",
    "Registered Office: {address}",
    "This document is uploaded as part of the technical bid.",
    "Certified true copy",
]

# --------------------------------------------------------------- Tenders
TENDER_TEMPLATES = [
    # Mimics the "Bid Details" table of a real GeM bid document
    """Bid Document
Bid Details
Bid Number: {bid_no}
Dated: {bid_start}
Bid End Date/Time {bid_end} 15:00:00
Bid Opening Date/Time {bid_end} 15:30:00
Ministry/State Name {ministry}
Organisation Name {org}
Item Category {category}
{turnover_line}
{experience_line}
Past Experience of Similar Services required Yes
MSE Exemption for Years of Experience and Turnover {mse}
Startup Exemption for Years of Experience and Turnover No
Document required from seller Experience Criteria, Bidder Turnover, GST Registration Certificate, PAN Card
EMD Detail
{emd_line}
Buyer Added Bid Specific Terms and Conditions
1. The bidder must upload a copy of PAN card and GST registration certificate.
2. Generic: Bidder shall submit only the documents requested.""",
    # Prose "Eligibility Criteria" section as seen in ATC documents
    """{org}
Notice Inviting Tender through GeM - {bid_no}
Name of work: {category}
Last date for submission of bids: {bid_end}
ELIGIBILITY CRITERIA
The bidder must satisfy all of the following conditions:
a) The bidder must be registered under GST and should submit a valid GST registration certificate.
b) The bidder must submit a copy of the PAN card of the firm.
{turnover_prose}
{experience_prose}
{emd_prose}
{mse_prose}
Bids not accompanied by the above documents shall be summarily rejected.""",
    # Short ATC list style
    """Additional Terms and Conditions (ATC) - {bid_no}
Buyer: {org}
Bids must be submitted on or before {bid_end}.
Qualification requirements for {category}:
1. Copy of GST registration certificate and PAN of the bidder.
{turnover_prose}
{experience_prose}
{emd_prose}
{mse_prose}""",
]

# Sentences that mention OTHER document types. Real documents often refer to
# each other ("copy of PAN enclosed"), which makes classification harder.
DISTRACTORS = {
    "GST": ["The bidder is registered under the Goods and Services Tax Act.",
            "GST registration certificate is enclosed separately."],
    "PAN": ["Copy of the PAN card of the firm is enclosed.",
            "Income tax returns of the firm are available on request."],
    "TURNOVER": ["Turnover details are given in the Chartered Accountant certificate.",
                 "Audited balance sheets of the last three years are attached."],
    "EXPERIENCE": ["Experience certificates from previous clients are attached.",
                   "Work orders of similar services are enclosed."],
    "EMD": ["Earnest money has been submitted through bank guarantee.",
            "The bid security is furnished as per the bid document."],
    "MSME": ["The firm is registered as a micro enterprise on the Udyam portal.",
             "MSE exemption is claimed as per the Public Procurement Policy."],
}
