"""Inverse the authored OpenCV pinhole distortion for optical-axis depth."""
import numpy as np


def optical_rays(calibration):
    width, height = calibration["resolution"]
    matrix = np.asarray(calibration["K"])
    coeffs = list(calibration["distortion"])
    if len(coeffs) > 12:
        raise ValueError("Expected OpenCV pinhole distortion without sensor tilt")
    k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4 = coeffs + [0.] * (12 - len(coeffs))
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    xd = (u - matrix[0, 2]) / matrix[0, 0]
    yd = (v - matrix[1, 2]) / matrix[1, 1]
    x, y = xd.copy(), yd.copy()
    for _ in range(10):
        r2 = x*x + y*y
        r4, r6 = r2*r2, r2*r2*r2
        inverse = (1 + k4*r2 + k5*r4 + k6*r6) / (1 + k1*r2 + k2*r4 + k3*r6)
        dx = 2*p1*x*y + p2*(r2 + 2*x*x) + s1*r2 + s2*r4
        dy = p1*(r2 + 2*y*y) + 2*p2*x*y + s3*r2 + s4*r4
        x = (xd - dx) * inverse
        y = (yd - dy) * inverse
    return np.stack((x, y, np.ones_like(x)), axis=-1).astype(np.float32)
