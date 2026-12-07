"""CNN custom para embeddings faciales (Modelo A). Entrada: (B, 3, 112, 112) normalizada con preprocess.py.

- FaceCNN       : extractor de embeddings (lo que se exporta y usa la app).
- FaceClassifier: FaceCNN + capa lineal sobre N identidades. Solo se usa para entrenar con
                  softmax / cross-entropy; después se descarta y se conserva `backbone`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class ConvBlock(nn.Module):
    """2 x (conv3x3 - BN - ReLU) + MaxPool2: reduce la resolución a la mitad."""
    def __init__(self, c_in, c_out):
        super().__init__()
        self.body = nn.Sequential(conv_bn_relu(c_in, c_out), conv_bn_relu(c_out, c_out), nn.MaxPool2d(2))

    def forward(self, x):
        return self.body(x)


class FaceCNN(nn.Module):
    def __init__(self, emb_dim=128, widths=(32, 64, 128, 256), head="flatten", dropout=0.3, face_size=112):
        super().__init__()
        assert head in ("flatten", "gap"), head
        blocks, c = [], 3
        for w in widths:
            blocks.append(ConvBlock(c, w))
            c = w
        self.features = nn.Sequential(*blocks)

        side = face_size // 2 ** len(widths)                # 112 / 2^4 = 7
        if head == "gap":
            pool, feat = nn.AdaptiveAvgPool2d(1), c
        else:
            pool, feat = nn.Identity(), c * side * side
        self.embed = nn.Sequential(
            pool, nn.Flatten(), nn.Dropout(dropout), nn.Linear(feat, emb_dim), nn.BatchNorm1d(emb_dim)
        )
        self.emb_dim = emb_dim
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x, normalize=True):
        """normalize=True  -> embedding normalizado L2 (inferencia / evaluación / ONNX).
        normalize=False -> embedding sin normalizar: es la entrada del clasificador durante el entrenamiento."""
        z = self.embed(self.features(x))
        return F.normalize(z, dim=1) if normalize else z


class FaceClassifier(nn.Module):
    """FaceCNN + Linear(emb_dim, n_classes). Devuelve logits para CrossEntropyLoss.
    El embedding que se usa en la app es la capa previa al clasificador: `self.backbone`."""
    def __init__(self, n_classes, **cnn_kwargs):
        super().__init__()
        self.backbone = FaceCNN(**cnn_kwargs)
        self.head = nn.Linear(self.backbone.emb_dim, n_classes)

    def forward(self, x):
        return self.head(self.backbone(x, normalize=False))