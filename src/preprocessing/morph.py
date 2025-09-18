import numpy as np

def _pad(img, k):
    return np.pad(img, ((k//2,k//2),(k//2,k//2)), mode='constant', constant_values=0)

def dilate_manual(bin_img, kernel):
    h, w = bin_img.shape
    kh, kw = kernel.shape
    p = _pad(bin_img, kh)
    out = np.zeros_like(bin_img)
    for i in range(h):
        for j in range(w):
            region = p[i:i+kh, j:j+kw]
            if np.any(region[kernel==1]==255):
                out[i,j]=255
    return out

def erode_manual(bin_img, kernel):
    h, w = bin_img.shape
    kh, kw = kernel.shape
    p = _pad(bin_img, kh)
    out = np.zeros_like(bin_img)
    for i in range(h):
        for j in range(w):
            region = p[i:i+kh, j:j+kw]
            if np.all(region[kernel==1]==255):
                out[i,j]=255
    return out
