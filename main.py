import cv2
import argparse
from src.segmentation.segment import segment_image
from src.classification.classify import classify_region, describe_region
from src.utils.writer import write_output_for_image
from src.preprocessing.deskew import deskew_image
from src.utils.ocr_utils import check_tesseract

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input image")
    parser.add_argument("--output_dir", default="outputs", help="Directory to save JSON output")
    args = parser.parse_args()

    if not check_tesseract():
        return

    img = cv2.imread(args.input)
    if img is None:
        print("Error: Could not read input image.")
        return

    img = deskew_image(img)
    boxes = segment_image(img)
    regions = []

    for box in boxes:
        class_id, class_name, extra = classify_region(box, img)
        desc = describe_region(class_name, box, img)
        x, y, w, h = [int(v) for v in box]
        region = {
            "bbox": [x, y, w, h],
            "class_id": class_id,
            "class_name": class_name,
            "extra": extra,
            "description": desc,
            "text": None,
            "language": None
        }
        # For List/Text regions, extract text
        if class_name in ["List", "Text"]:
            from src.utils.ocr_utils import extract_text_region
            x1, y1, w1, h1 = x, y, w, h
            text, language = extract_text_region(img[y1:y1+h1, x1:x1+w1])
            region["text"] = text
            region["language"] = language
        regions.append(region)

    outpath = write_output_for_image(args.input, regions, args.output_dir)
    print(f"Output written to: {outpath}")

if __name__ == "__main__":
    main()
