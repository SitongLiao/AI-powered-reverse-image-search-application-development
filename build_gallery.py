import os
import pandas as pd
import numpy as np
import requests
from PIL import Image
from io import BytesIO
from tqdm import tqdm
from dinov2_numpy import Dinov2Numpy
from preprocess_image import resize_short_side

# === 配置区域 ===
CSV_PATH = "data.csv"
NPZ_PATH = "vit-dinov2-base.npz"
SAVE_PATH = "gallery_features.npy"
INDEX_PATH = "gallery_index.csv"
SAVE_DIR = "./gallery_images/"
SAVE_INTERVAL = 100  # 每处理100张图片自动保存一次
MAX_IMAGES = 50000  # 新增：设置最大处理张数

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)


def download_and_extract():
    # 1. 加载模型
    print("正在加载权重并初始化模型...")
    weights = np.load(NPZ_PATH)
    vit = Dinov2Numpy(weights)

    # 2. 读取数据并检查断点
    df = pd.read_csv(CSV_PATH)
    urls = df['image_url'].tolist()

    gallery_features = []
    valid_indices = []
    processed_urls = set()

    # 加载已有的进度
    if os.path.exists(INDEX_PATH) and os.path.exists(SAVE_PATH):
        print("检测到已有进度，正在加载断点...")
        old_index_df = pd.read_csv(INDEX_PATH)
        gallery_features = np.load(SAVE_PATH).tolist()
        valid_indices = old_index_df.values.tolist()
        processed_urls = set(old_index_df['original_url'].tolist())
        print(f"成功加载断点：已跳过前 {len(processed_urls)} 张图片。")
        print(f"当前已处理：{len(gallery_features)} 张，目标：{MAX_IMAGES} 张")

    print(f"开始处理，剩余任务量: {len(urls) - len(processed_urls)} 张图片...")

    for i, img_url in enumerate(tqdm(urls)):
        # 如果该 URL 已经处理过，直接跳过
        if img_url in processed_urls:
            continue

        # --- 修改这里：达到50,000张时停止 ---
        if len(gallery_features) >= MAX_IMAGES:
            print(f"\n已达到目标 {MAX_IMAGES} 张图片，停止处理。")
            break

        img_id = i
        try:
            # A. 下载
            response = requests.get(img_url, timeout=10)
            if response.status_code != 200:
                continue

            # B. 保存原图（用于Web展示）
            img_data = BytesIO(response.content)
            img = Image.open(img_data).convert("RGB")
            local_img_path = os.path.join(SAVE_DIR, f"{img_id}.jpg")
            img.save(local_img_path)

            # C. 预处理 & 提取特征
            pixel_values = resize_short_side(local_img_path)
            feature = vit(pixel_values)

            # L2 归一化
            feat_norm = feature / (np.linalg.norm(feature, ord=2, axis=-1, keepdims=True) + 1e-12)

            gallery_features.append(feat_norm.flatten())
            valid_indices.append([img_id, img_url, local_img_path])
            processed_urls.add(img_url)
            # D. 定时保存备份
            if len(valid_indices) % SAVE_INTERVAL == 0:
                np.save(SAVE_PATH, np.array(gallery_features))
                pd.DataFrame(valid_indices, columns=['id', 'original_url', 'local_path']).to_csv(INDEX_PATH,
                                                                                                 index=False)

        except Exception:
            continue

    # 4. 最终完成保存
    if gallery_features:
        np.save(SAVE_PATH, np.array(gallery_features))
        pd.DataFrame(valid_indices, columns=['id', 'original_url', 'local_path']).to_csv(INDEX_PATH, index=False)
        print(f"\n✅ 处理完成！共提取 {len(gallery_features)} 张特征。")
    else:
        print("❌ 未能提取到任何新特征。")


if __name__ == "__main__":
    download_and_extract()