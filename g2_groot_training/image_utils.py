"""Identical camera preprocessing for dataset creation and policy execution."""
import cv2
import numpy as np


def resize_with_padding(image, size):
    height, width = size
    scale = min(width / image.shape[1], height / image.shape[0])
    new_w, new_h = round(image.shape[1]*scale), round(image.shape[0]*scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    y, x = (height-new_h)//2, (width-new_w)//2
    canvas[y:y+new_h, x:x+new_w] = resized
    return canvas
