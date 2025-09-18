import cv2
import pytesseract
from langdetect import detect
import platform
import os

# Auto-detect Tesseract on Windows
if platform.system() == "Windows":
    possible_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"
    ]
    for path in possible_paths:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            break

def check_tesseract():
    """Check if Tesseract is installed and accessible."""
    try:
        version = pytesseract.get_tesseract_version()
        print(f"Tesseract found: {version}")
        return True
    except pytesseract.TesseractNotFoundError:
        print("Tesseract not found! Please install or set the path manually.")
        return False

def extract_text_region(region, lang="eng+hin+fas+ara+urd+nep"):
    """Extract text from an image region using Tesseract and detect language."""
    if region is None or region.size == 0:
        return "", None
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    text = pytesseract.image_to_string(thresh, lang=lang, config="--psm 6").strip()
    language = None
    if text:
        try:
            language = detect(text)
        except:
            language = "Unknown"
    return text if text else None, language
