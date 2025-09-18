import cv2
from src.segmentation.segment import segment_image

# Input image
img = cv2.imread("examples/doc_00001.png")

# Run segmentation
boxes = segment_image(img)
print("Detected boxes:", boxes)
