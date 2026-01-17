import numpy as np

from dinov2_numpy import Dinov2Numpy
from preprocess_image import center_crop

weights = np.load("vit-dinov2-base.npz")
vit = Dinov2Numpy(weights)

cat_pixel_values = center_crop("./demo_data/cat.jpg")
cat_feat = vit(cat_pixel_values)

dog_pixel_values = center_crop("./demo_data/dog.jpg")
dog_feat = vit(dog_pixel_values)

# 新增：加载参考特征并校验容忍度
ref_feats = np.load("./demo_data/cat_dog_feature.npy")
ref_cat_feat = ref_feats[0:1]
ref_dog_feat = ref_feats[1:2]

# 计算绝对误差（原有逻辑）
cat_diff = np.mean(np.abs(cat_feat - ref_cat_feat))
dog_diff = np.mean(np.abs(dog_feat - ref_dog_feat))
max_diff = max(cat_diff, dog_diff)

# ========== 新增：余弦相似度计算 ==========
def cosine_similarity(feat1, feat2):
    """计算两个特征向量的余弦相似度（归一化后点积）"""
    # 防止除零错误，添加极小值
    norm1 = np.linalg.norm(feat1) + 1e-12
    norm2 = np.linalg.norm(feat2) + 1e-12
    # 归一化后计算点积
    sim = np.dot(feat1.flatten(), feat2.flatten()) / (norm1 * norm2)
    return sim

# 计算猫/狗特征与参考特征的余弦相似度
cat_cosine_sim = cosine_similarity(cat_feat, ref_cat_feat)
dog_cosine_sim = cosine_similarity(dog_feat, ref_dog_feat)

# 输出校验结果（原有输出）
print(f"猫特征平均绝对误差: {cat_diff:.6f}")
print(f"狗特征平均绝对误差: {dog_diff:.6f}")
print(f"最大平均绝对误差: {max_diff:.6f}")

# ========== 新增：余弦相似度输出 ==========
print(f"\n===== 余弦相似度校验结果 =====")
print(f"猫特征与参考特征余弦相似度: {cat_cosine_sim:.8f}")
print(f"狗特征与参考特征余弦相似度: {dog_cosine_sim:.8f}")
print(f"余弦相似度阈值参考（合格线）: ≥ 0.999")  # 对应0.001的绝对误差容忍度

# 详细报告展示（原有逻辑）
print(f"\n" + "="*30)
print(f"猫特征误差偏移: {cat_diff:.8f}")
print(f"狗特征误差偏移: {dog_diff:.8f}")
print(f"当前最大偏差: {max_diff:.8f}")

print("="*30)