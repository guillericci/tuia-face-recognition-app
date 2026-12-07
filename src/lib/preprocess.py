"""Preprocesamiento de entrada del modelo: una sola definición para la notebook y face_service.py.

  entrada : rostro alineado, np.ndarray uint8 (H, W, 3), FACE_SIZE x FACE_SIZE
  salida  : np.ndarray float32 (3, H, W), canales RGB, valores en [-1, 1] -> (x - 127.5) / 127.5
"""
import cv2
import numpy as np

MEAN = 127.5
STD = 127.5


def rgb_to_chw(img_rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 HWC -> float32 CHW normalizado a [-1, 1]."""
    x = (img_rgb.astype(np.float32) - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def bgr_to_chw(img_bgr: np.ndarray) -> np.ndarray:
    """Entrada de cv2.imread / AlignedFace.image (BGR) -> mismo tensor que rgb_to_chw."""
    return rgb_to_chw(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))