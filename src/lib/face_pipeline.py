"""Pipeline de detección + alineación compartido entre las notebooks y face_service.py.
Convención: toda imagen es un np.ndarray BGR uint8 (como devuelve cv2.imread)."""
from __future__ import annotations
import cv2
import numpy as np
from insightface.utils import face_align


def build_detector(det_thresh: float = 0.5, det_size: tuple = (320, 320),providers=("CPUExecutionProvider",), ctx_id=-1, model_name: str = "buffalo_l"):
    """SCRFD de InsightFace, solo el módulo de detección (cajas + 5 landmarks)."""
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name=model_name, allowed_modules=["detection"], providers=list(providers))
    app.prepare(ctx_id=ctx_id, det_thresh=det_thresh, det_size=det_size)
    return app


class SCRFDDetector:
    """SCRFD cargado desde un archivo .onnx, con la misma interfaz `get()` que
    FaceAnalysis(allowed_modules=["detection"]). Reproduce FaceAnalysis.get sin el resto
    de los módulos, así detect_boxes y align_from_box funcionan igual con ambos."""

    def __init__(self, model):
        self.det_model = model

    def get(self, img: np.ndarray, max_num: int = 0):
        from insightface.app.common import Face
        bboxes, kpss = self.det_model.detect(img, max_num=max_num, metric="default")
        return [Face(bbox=bboxes[i, 0:4], kps=None if kpss is None else kpss[i], det_score=bboxes[i, 4])
                for i in range(bboxes.shape[0])]


def build_detector_from_file(model_path, det_thresh: float = 0.5, det_size: tuple = (320, 320),
                             providers=("CPUExecutionProvider",), ctx_id=-1) -> SCRFDDetector:
    """Mismo detector que build_detector (det_10g.onnx de buffalo_l), pero leído de un archivo
    local: la app no depende de descargar el paquete de InsightFace al arrancar."""
    from insightface.model_zoo import get_model
    model = get_model(str(model_path), providers=list(providers))
    model.prepare(ctx_id=ctx_id, input_size=tuple(det_size), det_thresh=det_thresh)
    return SCRFDDetector(model)


def clip_xyxy(x1, y1, x2, y2, h, w):
    """Recorta la caja a los límites de la imagen, garantizando área >= 1 px."""
    x1 = max(0, min(x1, w - 1)); x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h - 1)); y2 = max(0, min(y2, h))
    if x2 <= x1: x2 = min(x1 + 1, w)
    if y2 <= y1: y2 = min(y1 + 1, h)
    return x1, y1, x2, y2


def iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def detect_boxes(app, image: np.ndarray, pad_frac: float = 0.5, min_face_size: int = 20):
    """Devuelve list[tuple[int, int, int, int]] = (x1, y1, x2, y2) en píxeles de la imagen
    original, ordenadas de mayor a menor área. Lista vacía si no hay rostros."""
    h, w = image.shape[:2]
    pad = int(round(pad_frac * max(h, w)))
    big = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    boxes = []
    for f in app.get(big):
        x1, y1, x2, y2 = (int(round(float(v) - pad)) for v in f.bbox)
        x1, y1, x2, y2 = clip_xyxy(x1, y1, x2, y2, h, w)
        if min(x2 - x1, y2 - y1) < min_face_size:
            continue
        boxes.append((x1, y1, x2, y2))
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return boxes


def align_from_box(app, image: np.ndarray, box, margin: float = 0.5,
                   face_size: int = 112, min_iou: float = 0.3):
    """Alinea el rostro de `box` usando 5 landmarks.
    Devuelve dict con:
      image     : rostro alineado face_size x face_size, BGR uint8
      keypoints : array (5, 2) en coordenadas RELATIVAS a la esquina sup-izq de la caja
      bbox, det_score, iou
    o None si no se pudo re-detectar el rostro dentro de la caja."""
    x1, y1, x2, y2 = (int(v) for v in box)
    bw, bh = x2 - x1, y2 - y1
    m = int(round(margin * max(bw, bh)))

    # Recorte con margen; el borde negro cubre las zonas fuera de la imagen
    padded = cv2.copyMakeBorder(image, m, m, m, m, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    crop = padded[y1:y2 + 2 * m, x1:x2 + 2 * m]
    box_in_crop = np.array([m, m, m + bw, m + bh], dtype=np.float32)

    # Re-detectar y quedarse con la cara que mejor solapa con la caja dada
    best, best_iou = None, 0.0
    for f in app.get(crop):
        i = iou_xyxy(f.bbox, box_in_crop)
        if i > best_iou:
            best, best_iou = f, i
    if best is None or best_iou < min_iou:
        return None

    kps_crop = best.kps.astype(np.float32)
    aligned = face_align.norm_crop(crop, landmark=kps_crop, image_size=face_size)
    return {
        "bbox": (x1, y1, x2, y2),
        "image": aligned,
        "keypoints": kps_crop - m,          # relativos a la caja (ver análisis)
        "det_score": float(best.det_score),
        "iou": best_iou,
    }