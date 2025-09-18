import cv2
import numpy as np

def deskew_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sob = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
    edges = cv2.Canny(sob, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi/180, 200)
    angle = 0.0
    if lines is not None:
        angles = []
        for l in lines[:, 0]:
            rho, theta = l
            a = (theta - np.pi/2) * 180.0 / np.pi
            if abs(a) < 45:
                angles.append(a)
        if len(angles) > 0:
            angle = float(np.median(angles))
    if abs(angle) < 0.1:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    deskewed = cv2.warpAffine(img, M, (w,h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return deskewed
