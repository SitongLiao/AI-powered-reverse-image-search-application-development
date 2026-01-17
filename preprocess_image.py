import numpy as np
from PIL import Image

def center_crop(img_path, crop_size=224):
    # Step 1: load image
    image = Image.open(img_path).convert("RGB")

    # Step 2: center crop
    w, h = image.size
    left = (w - crop_size) // 2
    top = (h - crop_size) // 2
    right = left + crop_size
    bottom = top + crop_size
    image = image.crop((left, top, right, bottom))  # PIL Image, size (224, 224)

    # Step 3: to_numpy
    image = np.array(image).astype(np.float32) / 255.0  # (H, W, C)

    # Step 4: norm
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std  # (H, W, C)
    image = image.transpose(2, 0, 1) # (C, H, W)
    return image[None] # (1, C, H, W)


def resize_short_side(img_path, target_size=224):
    image = Image.open(img_path).convert("RGB")
    w, h = image.size

    # 计算缩放比例
    scale = target_size / min(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # 强制为 14 的倍数 (向下取整)
    new_w = (new_w // 14) * 14
    new_h = (new_h // 14) * 14

    # 执行 Resize
    image = image.resize((new_w, new_h), Image.BICUBIC)

    # 归一化
    image_np = np.array(image, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    image_np = (image_np - mean) / std
    image_np = image_np.transpose(2, 0, 1)

    return image_np[None]