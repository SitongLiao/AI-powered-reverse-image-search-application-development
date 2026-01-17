import os
import numpy as np
import pandas as pd
from django.shortcuts import render, redirect, get_object_or_404
from django.conf import settings
from django.http import JsonResponse, FileResponse, HttpResponseNotFound
from .models import SearchHistory

# 导入你提供的核心处理文件
from preprocess_image import center_crop, resize_short_side
from dinov2_numpy import Dinov2Numpy

# --- 路径硬核配置 ---
# BASE_DIR: C:\以图搜图\frontend
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ROOT_DIR: C:\以图搜图
ROOT_DIR = os.path.dirname(BASE_DIR)

MODEL_PATH = os.path.join(ROOT_DIR, 'vit-dinov2-base.npz')
GALLERY_FEATURES = os.path.join(ROOT_DIR, 'gallery_features.npy')
GALLERY_INDEX = os.path.join(ROOT_DIR, 'gallery_index.csv')
# 你的图库位置：C:\以图搜图\gallery_images
GALLERY_IMG_DIR = os.path.join(ROOT_DIR, 'gallery_images')

_RES = {'model': None, 'feats': None, 'df': None}


def load_resources():
    if _RES['model'] is None:
        try:
            _RES['model'] = Dinov2Numpy(np.load(MODEL_PATH))
            _RES['feats'] = np.load(GALLERY_FEATURES)
            _RES['df'] = pd.read_csv(GALLERY_INDEX)
            print(">>> 资源加载成功")
        except Exception as e:
            print(f">>> 加载失败: {e}")
    return _RES['model'], _RES['feats'], _RES['df']


# --- 视图函数 ---

def home(request):
    if request.method == 'POST' and request.FILES.get('query_image'):
        query_img_file = request.FILES['query_image']
        history = SearchHistory.objects.create(query_image=query_img_file)
        return redirect('search_result', history_id=history.id)
    return render(request, 'retrieval/home.html')


def search_result(request, history_id):
    history = get_object_or_404(SearchHistory, id=history_id)
    model, gallery_feats, gallery_df = load_resources()

    try:
        # 1. 预处理 (如果100%相似度不对，请切换 resize_short_side 或 center_crop)
        input_tensor = resize_short_side(history.query_image.path, target_size=224)

        # 2. 提取并归一化特征
        query_feat = model(input_tensor).flatten()
        q_norm = query_feat / (np.linalg.norm(query_feat) + 1e-10)
        g_norms = gallery_feats / (np.linalg.norm(gallery_feats, axis=1, keepdims=True) + 1e-10)

        # 3. 计算相似度
        similarities = np.dot(g_norms, q_norm)
        top_indices = np.argsort(similarities)[::-1][:25]

        # 4. 构建结果
        results = []
        # 优先查找 'local_path' 列，否则取第一列
        col_name = 'local_path' if 'local_path' in gallery_df.columns else gallery_df.columns[0]

        for idx in top_indices:
            raw_name = str(gallery_df.iloc[idx][col_name])
            filename = os.path.basename(raw_name)

            # 自动补全后缀，解决 GET /gallery_serve/3 报404的问题
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                filename = f"{filename}.jpg"

            results.append({
                'url': f"/gallery_serve/{filename}",
                'similarity': f"{similarities[idx] * 100:.2f}%"
            })

        return render(request, 'retrieval/search_result.html', {
            'history': history,
            'results': results,
            'query_img_url': history.query_image.url
        })
    except Exception as e:
        return render(request, 'retrieval/search_result.html', {'history': history, 'error': str(e)})


def serve_gallery_image(request, filename):
    """关键：由于 gallery_images 不在 media 下，需要此函数读取根目录图片"""
    file_path = os.path.join(GALLERY_IMG_DIR, filename)
    if os.path.exists(file_path):
        return FileResponse(open(file_path, 'rb'), content_type="image/jpeg")
    return HttpResponseNotFound()


def history_list(request):
    histories = SearchHistory.objects.all().order_by('-search_time')
    return render(request, 'retrieval/history_list.html', {'histories': histories})


def delete_history(request, history_id):
    if request.method == 'POST':
        try:
            history = get_object_or_404(SearchHistory, id=history_id)
            # 1. 删除物理文件（可选，节省空间）
            if history.query_image and os.path.exists(history.query_image.path):
                os.remove(history.query_image.path)
            # 2. 删除数据库记录
            history.delete()
            return JsonResponse({'status': 'success'})
        except Exception as e:
            return JsonResponse({'status': 'error', 'msg': str(e)})
    return JsonResponse({'status': 'error', 'msg': '无效的请求方法'})


def test_model(request):
    m, f, d = load_resources()
    return render(request, 'retrieval/test_model.html', {
        'status': "✅ 运行中" if m else "❌ 加载失败",
        'gallery_count': len(d) if d is not None else 0
    })