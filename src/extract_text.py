"""Stage 1 — Text extraction from PDF / TXT files."""
import re
from pathlib import Path

import pdfplumber


def extract_text(path_or_file, filename=None):
    """Accepts a path or a file-like object (e.g. a Streamlit upload)."""
    name = str(filename or getattr(path_or_file, "name", path_or_file)).lower()
    if name.endswith(".pdf"):
        with pdfplumber.open(path_or_file) as pdf:
            text = "\n".join((page.extract_text() or "") for page in pdf.pages)
    else:
        if isinstance(path_or_file, (str, Path)):
            text = Path(path_or_file).read_text(encoding="utf-8", errors="ignore")
        else:
            raw = path_or_file.read()
            text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw
    return clean_text(text)


def clean_text(text):
    text = re.sub(r"\(cid:\d+\)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()
