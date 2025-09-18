import numpy as np

def to_grayscale_manual(img):
    if img is None:
        raise ValueError("Input image is None")
    if img.ndim == 2:
        return img.copy()
    r = img[:,:,2].astype(np.uint16)
    g = img[:,:,1].astype(np.uint16)
    b = img[:,:,0].astype(np.uint16)
    gray = (299*r + 587*g + 114*b)//1000
    return np.clip(gray, 0, 255).astype(np.uint8)

def conv2d_manual(img, kernel, padding=0):
    img = img.astype(np.float32)
    ih, iw = img.shape
    kh, kw = kernel.shape
    pimg = np.pad(img, ((padding,padding),(padding,padding)), 'constant', constant_values=0)
    k = np.flipud(np.fliplr(kernel)).astype(np.float32)
    out = np.zeros((ih, iw), dtype=np.float32)
    for i in range(ih):
        for j in range(iw):
            region = pimg[i:i+kh, j:j+kw]
            out[i,j] = (region*k).sum()
    return out

def gaussian_kernel(k=5, sigma=1.0):
    ax = np.arange(-k//2+1., k//2+1.)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2)/(2.*sigma**2))
    kernel /= kernel.sum()
    return kernel

def gaussian_blur_manual(gray, ksize=5, sigma=1.0):
    kernel = gaussian_kernel(ksize, sigma)
    out = conv2d_manual(gray, kernel, padding=ksize//2)
    return np.clip(out, 0, 255).astype(np.uint8)

def sobel_edges_manual(gray):
    kx = np.array([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=np.float32)
    ky = np.array([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=np.float32)
    gx = conv2d_manual(gray, kx, padding=1)
    gy = conv2d_manual(gray, ky, padding=1)
    mag = np.sqrt(gx**2 + gy**2)
    if mag.max()==0:
        return np.zeros_like(gray)
    mag = (mag/mag.max()*255.0).astype(np.uint8)
    return mag

def manual_threshold(gray, thresh=128):
    out = np.zeros_like(gray, dtype=np.uint8)
    out[gray>=thresh] = 255
    out[gray<thresh] = 0
    return out
