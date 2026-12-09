"""CNN custom para embeddings faciales (Modelo A). Entrada: (N, 3, 112, 112) normalizada con preprocess.py.

- FaceCNN       : extractor de embeddings (lo que se exporta y usa la app).
- FaceClassifier: FaceCNN + capa lineal sobre N identidades. Solo se usa para entrenar con
                  cross-entropy; después se descarta y se conserva `backbone`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(in_ch, out_ch):
    """2 x (Conv 3x3 + BatchNorm + ReLU) y MaxPool: reduce la resolución a la mitad."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class FaceCNN(nn.Module):
    """4 bloques conv (112 -> 7 px) + cabeza (flatten o GAP) + capa de embedding."""

    def __init__(self, emb_dim=128, widths=(32, 64, 128, 256), head="flatten", dropout=0.3, face_size=112):
        super().__init__()
        assert head in ("flatten", "gap"), head
        assert len(widths) == 4, "la arquitectura tiene 4 bloques"
        w1, w2, w3, w4 = widths

        self.features = nn.Sequential(
            conv_block(3, w1),     # 112 -> 56
            conv_block(w1, w2),    #  56 -> 28
            conv_block(w2, w3),    #  28 -> 14
            conv_block(w3, w4),    #  14 -> 7
        )

        side = face_size // 16                               # 112 / 2^4 = 7
        if head == "gap":
            self.pool = nn.AdaptiveAvgPool2d(1)              # (N, w4, 7, 7) -> (N, w4, 1, 1)
            in_features = w4
        else:
            self.pool = nn.Identity()                        # se aplana el mapa completo
            in_features = w4 * side * side

        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_features, emb_dim),
            nn.BatchNorm1d(emb_dim),
        )
        self.emb_dim = emb_dim

        for m in self.modules():                             # inicialización He para capas con ReLU
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x, normalize=True):
        """normalize=True  -> embedding normalizado L2 (inferencia / evaluación / ONNX).
        normalize=False -> embedding sin normalizar (entrada del clasificador al entrenar)."""
        z = self.embedding(self.pool(self.features(x)))
        return F.normalize(z, dim=1) if normalize else z


class FaceClassifier(nn.Module):
    """FaceCNN + Linear(emb_dim, n_classes). Devuelve logits para CrossEntropyLoss.
    El embedding que usa la app es la capa previa al clasificador: `self.backbone`."""

    def __init__(self, n_classes, **cnn_kwargs):
        super().__init__()
        self.backbone = FaceCNN(**cnn_kwargs)
        self.head = nn.Linear(self.backbone.emb_dim, n_classes)

    def forward(self, x):
        return self.head(self.backbone(x, normalize=False))