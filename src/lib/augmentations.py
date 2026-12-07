"""Pipeline de data augmentation para rostros alineados (FACE_SIZE x FACE_SIZE, RGB uint8).
Se aplica SOLO sobre el conjunto de entrenamiento. Escrito para albumentations >= 2.0."""
import albumentations as A
import cv2


def build_train_aug(p_geom=0.7, seed=None):
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.95, 1.05), translate_percent=(-0.04, 0.04), rotate=(-10, 10),
                 border_mode=cv2.BORDER_REFLECT_101, p=p_geom),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        ], p=0.8),
        A.ToGray(p=0.1),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5)),
            A.Downscale(scale_range=(0.4, 0.8)),
        ], p=0.3),
        A.GaussNoise(std_range=(0.02, 0.06), p=0.2),
        A.ImageCompression(quality_range=(50, 95), p=0.3),
        A.CoarseDropout(num_holes_range=(1, 2), hole_height_range=(0.15, 0.3),
                        hole_width_range=(0.15, 0.3), fill=0, p=0.3),
    ], seed=seed)