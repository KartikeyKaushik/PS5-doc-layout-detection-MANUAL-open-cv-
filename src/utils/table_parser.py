import cv2
import numpy as np
import pytesseract
from langdetect import detect

def detect_table_grid(gray):
    if len(gray.shape) == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bin_inv = 255 - bin_img

    scale_h = max(10, gray.shape[1] // 30)
    scale_v = max(10, gray.shape[0] // 30)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (scale_h, 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, scale_v))

    horizontals = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, horiz_kernel)
    verticals = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, vert_kernel)

    grid = cv2.bitwise_and(horizontals, verticals)
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return False, 0, 0

    xs, ys = [], []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        xs.append(x); ys.append(y)
    rows = len(np.unique(np.array(ys)//10))
    cols = len(np.unique(np.array(xs)//10))
    return (rows >= 2 and cols >= 2), rows, cols

def extract_text_from_cell(cell_img, lang="eng+hin+fas+ara+urd+nep"):
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    text = pytesseract.image_to_string(thresh, lang=lang, config="--psm 6").strip()
    language = None
    if text:
        try:
            language = detect(text)
        except:
            language = "Unknown"
    return text if text else None, language

def parse_table_region(cropped_img):
    gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
    _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bin_inv = 255 - bin_img

    scale_h = max(8, cropped_img.shape[1] // 30)
    scale_v = max(8, cropped_img.shape[0] // 30)
    horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (scale_h,1))
    vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1,scale_v))
    horizontals = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, horiz)
    verticals = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, vert)

    table_mask = cv2.bitwise_or(horizontals, verticals)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    table_mask = cv2.dilate(table_mask, kernel, iterations=2)

    contours, _ = cv2.findContours(table_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cells = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 20 or h < 20:
            continue
        cell_img = cropped_img[y:y+h, x:x+w]
        text, language = extract_text_from_cell(cell_img)
        cells.append({'bbox':[int(x), int(y), int(w), int(h)], 'text': text, 'language': language})

    cells = sorted(cells, key=lambda c: (c['bbox'][1], c['bbox'][0]))
    return cells
