import os
import json
import cv2
import numpy as np

def unsharp_mask(image, kernel_size=(5, 5), sigma=1.0, amount=1.5, threshold=0):
    """
    Applies Unsharp Masking to enhance image sharpness.
    Parameters:
        image: Input image (grayscale or color)
        kernel_size: Size of Gaussian kernel
        sigma: Standard deviation for Gaussian blur
        amount: Strength of sharpening
        threshold: Threshold for low-contrast mask suppression
    """
    blurred = cv2.GaussianBlur(image, kernel_size, sigma)
    sharpened = cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)

    # Optional thresholding to avoid amplifying noise
    if threshold > 0:
        low_contrast_mask = np.absolute(image - blurred) < threshold
        np.copyto(sharpened, image, where=low_contrast_mask)
    return sharpened

def write_output_for_image(image_path, regions, output_dir='outputs', apply_sharpen=True):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    filename = os.path.basename(image_path)
    out = {"file_name": filename, "regions": regions}
    outpath = os.path.join(output_dir, os.path.splitext(filename)[0] + '.json')

    # Apply unsharp mask sharpening if enabled
    if apply_sharpen:
        image = cv2.imread(image_path)
        if image is not None:
            sharpened = unsharp_mask(image)
            sharp_path = os.path.join(output_dir, os.path.splitext(filename)[0] + '_sharpened.png')
            cv2.imwrite(sharp_path, sharpened)

    # Write JSON output
    with open(outpath, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    return outpath
