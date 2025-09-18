# Manual Layout Analysis with OpenCV + NumPy

This project performs manual, rule-based document layout analysis for multilingual documents (English, Hindi, Urdu, Arabic, Persian, Nepali).

## Features
- Manual grayscale, thresholding, convolution, Gaussian blur
- Manual morphological operations (erosion, dilation)
- Deskew using manual Sobel edges + Hough transform
- Region segmentation using connected components + heuristics
- Rule-based classification into Title, Text, List, Table, Figure
- OCR with Tesseract
- Simple Unicode-based script detection
- JSON output per image with bounding boxes, class labels, text, and descriptions

## Installation
```bash
pip install -r requirements.txt
```

Also install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract).  
Configure pytesseract in `src/utils/ocr_utils.py` if needed.

## Usage
```bash
python main.py --input examples/sample1.png
```

Outputs will be saved in `outputs/` as JSON files.
