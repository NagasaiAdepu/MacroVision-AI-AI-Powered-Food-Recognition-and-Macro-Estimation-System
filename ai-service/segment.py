"""Segmentation: refine each detection box into an outline with OpenCV GrabCut."""
import cv2
import numpy as np


def clamp_box(box_2d, width: int, height: int):
    """[ymin, xmin, ymax, xmax] on a 0-1000 scale -> pixel (x, y, w, h), or None."""
    try:
        ymin, xmin, ymax, xmax = (min(1000.0, max(0.0, float(v))) for v in box_2d)
    except (TypeError, ValueError):
        return None
    x1, x2 = int(xmin / 1000 * width), int(xmax / 1000 * width)
    y1, y2 = int(ymin / 1000 * height), int(ymax / 1000 * height)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return x1, y1, x2 - x1, y2 - y1


def segment(image_bgr: np.ndarray, box_2d):
    """Return {box, polygon, area_fraction} with coordinates normalised to 0-1."""
    h, w = image_bgr.shape[:2]
    scale = min(1.0, 480 / max(h, w))
    small = cv2.resize(image_bgr, None, fx=scale, fy=scale) if scale < 1 else image_bgr.copy()
    sh, sw = small.shape[:2]
    rect = clamp_box(box_2d, sw, sh)
    if rect is None:
        return None
    x, y, bw, bh = rect
    box = [x / sw, y / sh, bw / sw, bh / sh]
    result = {"box": box, "polygon": None, "area_fraction": None}
    if bw >= sw - 2 and bh >= sh - 2:
        return result  # no background left to learn from
    mask = np.zeros((sh, sw), np.uint8)
    bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.setRNGSeed(0)
        cv2.grabCut(small, mask, rect, bg, fg, 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return result
    binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return result
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < 0.15 * bw * bh:
        return result  # unreliable outline; keep the box only
    approx = cv2.approxPolyDP(largest, 0.006 * cv2.arcLength(largest, True), True)
    result["polygon"] = [[round(float(p[0][0]) / sw, 4), round(float(p[0][1]) / sh, 4)] for p in approx]
    result["area_fraction"] = round(float(area) / (sw * sh), 4)
    return result
