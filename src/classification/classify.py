import cv2
from src.utils.table_parser import detect_table_grid, parse_table_region

def classify_region(box, img):
    x, y, w, h = [int(v) for v in box]
    roi = img[y:y+h, x:x+w]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    text_pixels = (th==0).sum()
    area = max(1, w*h)
    density = text_pixels / float(area)

    # Table detection
    is_table, rows, cols = detect_table_grid(gray)
    if is_table:
        return 4, "Table", {"rows": rows, "cols": cols}

    # Figure detection
    if density < 0.01 and area > (img.shape[0]*img.shape[1])*0.05:
        return 5, "Figure", None

    # Title detection
    proj = gray.sum(axis=1)
    peaks = (proj < proj.mean()*0.9).sum()
    if peaks <= 3 and h < img.shape[0]*0.2:
        return 2, "Title", None

    # List detection
    if w < img.shape[1]*0.5 and density > 0.005 and h < img.shape[0]*0.5:
        return 3, "List", None

    return 1, "Text", None

def describe_region(class_name, box, img):
    x, y, w, h = [int(v) for v in box]
    if class_name == "Table":
        cells = parse_table_region(img[y:y+h, x:x+w])
        return {"type":"Table", "cells": cells, "count": len(cells)}
    if class_name == "Figure":
        return {"type":"Figure", "note": f"Figure region {x,y,w,h}"}
    return None
