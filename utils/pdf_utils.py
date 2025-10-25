# utils/pdf_utils.py
import tempfile
import os
from PyPDF2 import PdfReader
from pdf2image import convert_from_path
import pytesseract
from PIL import Image
from tqdm import tqdm

def extract_text_from_pdf_path(path, ocr_if_empty=True, dpi=200):
    """
    Extracts text from a PDF file path. If no selectable text found and ocr_if_empty=True,
    attempts OCR using pdf2image + pytesseract.
    """
    text_pages = []
    try:
        reader = PdfReader(path)
        for page in reader.pages:
            try:
                page_text = page.extract_text() or ""
                text_pages.append(page_text)
            except Exception:
                text_pages.append("")
    except Exception:
        # Could not read with PyPDF2 (corrupt or scanned) -> fallback to OCR if allowed
        text_pages = []

    combined = "\n".join(text_pages).strip()
    if combined:
        return combined

    # Fallback OCR (if installed)
    if ocr_if_empty:
        try:
            images = convert_from_path(path, dpi=dpi)
            ocr_text = []
            for img in images:
                ocr_text.append(pytesseract.image_to_string(img))
            return "\n".join(ocr_text)
        except Exception:
            return ""
    return ""


def extract_text_from_fileobj(file_obj, ocr_if_empty=True, dpi=200):
    """
    Accepts an uploaded file-like object (has .read()). Writes a temp file and extracts text.
    Returns the extracted text (string).
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_obj.read())
        tmp_path = tmp.name

    try:
        text = extract_text_from_pdf_path(tmp_path, ocr_if_empty=ocr_if_empty, dpi=dpi)
        return text
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


def extract_texts_from_files(file_list, ocr_if_empty=True, dpi=200, show_progress=False):
    """
    file_list: iterable of uploaded file-like objects
    returns: list of dicts: {"filename": name, "text": text}
    """
    results = []
    iterator = file_list
    if show_progress:
        iterator = tqdm(file_list, desc="Extracting PDFs", unit="file")
    for f in iterator:
        text = extract_text_from_fileobj(f, ocr_if_empty=ocr_if_empty, dpi=dpi)
        results.append({"filename": getattr(f, "name", "uploaded.pdf"), "text": text})
    return results
