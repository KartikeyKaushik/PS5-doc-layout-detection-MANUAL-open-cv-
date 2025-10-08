import numpy as np
import cv2

def _pad(img, k):
    return np.pad(img, ((k//2, k//2), (k//2, k//2)), mode='constant', constant_values=0)

def dilate_manual(bin_img, kernel):
    h, w = bin_img.shape
    kh, kw = kernel.shape
    p = _pad(bin_img, kh)
    out = np.zeros_like(bin_img)
    for i in range(h):
        for j in range(w):
            region = p[i:i+kh, j:j+kw]
            if np.any(region[kernel == 1] == 255):
                out[i, j] = 255
    return out

def erode_manual(bin_img, kernel):
    h, w = bin_img.shape
    kh, kw = kernel.shape
    p = _pad(bin_img, kh)
    out = np.zeros_like(bin_img)
    for i in range(h):
        for j in range(w):
            region = p[i:i+kh, j:j+kw]
            if np.all(region[kernel == 1] == 255):
                out[i, j] = 255
    return out


# ==========================
# 🔍 Unsharp Mask (USM) Sharpening
# ==========================
def unsharp_mask(image, kernel_size=(5, 5), sigma=1.0, amount=1.5, threshold=0):
    """
    Apply Unsharp Masking (USM) to sharpen an image using OpenCV and NumPy.

    Parameters:
    -----------
    image : np.ndarray
        Input image (grayscale or BGR).
    kernel_size : tuple
        Gaussian blur kernel size.
    sigma : float
        Gaussian standard deviation.
    amount : float
        Sharpening strength.
    threshold : int
        Minimum difference threshold for sharpening.

    Returns:
    --------
    np.ndarray
        Sharpened image.
    """
    if len(image.shape) == 3:  # Convert to float if color
        img = image.astype(np.float32)
    else:
        img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR).astype(np.float32)

    # Gaussian blur
    blurred = cv2.GaussianBlur(img, kernel_size, sigma)

    # Unsharp mask
    sharpened = img + amount * (img - blurred)

    # Optional thresholding for fine control
    if threshold > 0:
        low_contrast_mask = np.abs(img - blurred) < threshold
        np.copyto(sharpened, img, where=low_contrast_mask)

    # Clip to valid range and convert back
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    # Convert back to grayscale if needed
    if len(image.shape) == 2:
        sharpened = cv2.cvtColor(sharpened, cv2.COLOR_BGR2GRAY)

    return sharpened
