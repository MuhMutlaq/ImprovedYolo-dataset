"""Canny edge-guided unsharp masking.

The image is sharpened only around its Canny edges, so object outlines get crisper while flat water and sky are left
untouched (plain unsharp masking would also amplify the water texture and the JPEG noise).

    edges  = Canny(GaussianBlur(grey, 5x5), 80, 200, L2 gradient)
    W      = GaussianBlur(dilate(edges, 3x3), sigma 1.5), scaled to 0..1        (where detail is added)
    detail = image - GaussianBlur(image, sigma 2)                                (high frequencies)
    output = image + 1.5 * W * detail

Settings tuned by Person 2 of the team on the validation split.
"""
import cv2
import numpy as np

CANNY = {"blur": 5, "low": 80, "high": 200, "l2gradient": True}
SHARPEN = {"amount": 1.5, "sigma": 2.0, "edge_width": 3, "weight_blur": 1.5}


def canny_edges(img, blur=CANNY["blur"], low=CANNY["low"], high=CANNY["high"], l2gradient=CANNY["l2gradient"]):
    """Boolean edge map of a BGR (or grey) image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv2.GaussianBlur(gray, (blur, blur), 0)
    return cv2.Canny(gray, low, high, L2gradient=l2gradient) > 0


def edge_weight(edges, edge_width=SHARPEN["edge_width"], weight_blur=SHARPEN["weight_blur"]):
    """Soft 0..1 mask around the edges: thicken them, then blur."""
    e = cv2.dilate(edges.astype(np.uint8), np.ones((edge_width, edge_width), np.uint8))
    w = cv2.GaussianBlur(e.astype(np.float32), (0, 0), weight_blur)
    return np.clip(w / max(float(w.max()), 1e-6), 0, 1)


def canny_enhance(img, return_parts=False, amount=SHARPEN["amount"], sigma=SHARPEN["sigma"]):
    """Return the Canny edge-enhanced image (uint8 BGR); with return_parts also the edges and the weight map."""
    edges = canny_edges(img)
    w = edge_weight(edges)
    img_f = img.astype(np.float32)
    detail = img_f - cv2.GaussianBlur(img_f, (0, 0), sigma)
    out = np.clip(img_f + amount * w[..., None] * detail, 0, 255).astype(np.uint8)
    return (out, edges, w) if return_parts else out
