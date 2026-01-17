AI图搜图应用开发
一个基于DINOv2视觉Transformer模型的图像检索系统，支持上传图片并搜索相似图像，无需深度学习框架依赖，NumPy实现模型推理。
核心特性
NumPy实现：完整复现DINOv2-base模型，无需PyTorch/TensorFlow依赖
大规模图库：支持10,000+图像的特征提取与快速检索
智能预处理：自适应图像缩放，确保ViT patch尺寸兼容性
高性能搜索：基于余弦相似度的Top-25检索算法
现代Web界面：响应式设计，支持拖拽上传、实时预览
历史管理：完整搜索历史记录，支持查看与删除

环境安装
# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows
# 安装依赖
pip install -r requirements.txt

requirements.txt 内容
Django==4.2
numpy==1.24.3
pillow==10.0.0
pandas==2.0.3
requests==2.31.0
scipy==1.10.1
tqdm==4.65.0

模型验证
# 确保模型权重文件存在
# vit-dinov2-base.npz 应位于项目根目录
# 运行调试脚本验证模型正确性
python debug.py

构建图库
# 下载并处理图像数据（首次运行需较长时间）
python build_gallery.py

脚本功能：
从data.csv读取图像URL
下载图像至gallery_images/目录
预处理图像（缩放、标准化）
提取DINOv2特征并保存
支持断点续传，自动保存进度

启动Django服务
# 进入Django项目目录
cd frontend
# 数据库迁移
python manage.py makemigrations
python manage.py migrate
# 创建超级用户（可选）
python manage.py createsuperuser
# 启动开发服务器
python manage.py runserver


项目结构
C:\以图搜图\
├─ demo_data\                  # 示例数据目录（用途待明确）
├─ frontend\                   # Django项目根目录
│  ├─ frontend\                # 项目配置子目录
│  │  ├─ __init__.py           # 项目初始化文件
│  │  ├─ asgi.py               # ASGI服务配置（异步Web服务）
│  │  ├─ settings.py           # 项目核心配置（数据库、应用、静态资源等）
│  │  ├─ urls.py               # 项目主路由配置
│  │  └─ wsgi.py               # WSGI服务配置（同步Web服务）
│  ├─ media\                   # 媒体文件存储目录
│  │  ├─ gallery_images\       # 图库图像存储目录（用于检索匹配）
│  │  └─ query_images\         # 用户上传的查询图像存储目录
│  ├─ retrieval\               # 以图搜图核心应用目录
│  │  ├─ migrations\           # 数据库迁移文件目录
│  │  │  ├─ 0001_initial.py    # 初始迁移文件
│  │  │  ├─ 0002_searchhistory_result_c.py  # 模型字段更新迁移文件
│  │  │  └─ __init__.py
│  │  ├─ templates\retrieval\  # 应用模板文件目录
│  │  │  ├─ base.html          # 基础模板（页面布局复用）
│  │  │  ├─ history_detail.html  # 检索历史详情页
│  │  │  ├─ history_list.html  # 检索历史列表页
│  │  │  ├─ home.html          # 首页（图像上传页）
│  │  │  ├─ search_result.html # 检索结果展示页
│  │  │  └─ test_model.html    # 模型测试页
│  │  ├─ __init__.py           # 应用初始化文件
│  │  ├─ admin.py              # Django后台管理配置
│  │  ├─ apps.py               # 应用配置文件
│  │  ├─ models.py             # 数据模型定义（如SearchHistory）
│  │  ├─ tests.py              # 应用测试用例
│  │  ├─ urls.py               # 应用路由配置
│  │  └─ views.py              # 应用视图函数（核心业务逻辑）
│  └─ manage.py                # Django命令行工具（启动服务、迁移数据库等）
├─ gallery_images\             # 额外的图库图像目录（可能是初始图库资源）
├─ media\                      # 重复的媒体文件目录（建议与frontend内的media统一）
├─ staticfiles\                # 静态文件收集目录（Django collectstatic命令生成）
├─ build_gallery.py            # 图库构建脚本（预计算图库特征等）
├─ data.csv                    # 辅助数据文件（用途待明确）
├─ db.sqlite3                  # SQLite数据库文件（存储检索历史等数据）
├─ debug.py                    # 调试脚本（模型测试、功能验证等）
├─ dinov2_numpy.py             # DINOv2模型封装脚本（特征提取接口）
├─ gallery_features.npy        # 预计算的图库图像特征向量文件
├─ gallery_index.csv           # 图库图像索引文件（记录图像路径、文件名等）
├─ preprocess_image.py         # 图像预处理脚本（尺寸调整、标准化等）
├─ readme.txt                  # 项目说明文档
└─ vit-dinov2-base.npz         # DINOv2预训练模型权重文件

使用指南
图像搜索流程
上传图片
访问主页 http://127.0.0.1:8000
拖拽图片到上传区域 或 点击选择文件
支持 JPG、PNG 格式，最大 10MB

查看结果
系统自动提取特征并计算相似度
显示Top-25最相似图像
每张结果标注相似度百分比
左侧显示查询图像及搜索信息

管理历史
点击导航栏"搜索历史"查看所有记录
可查看历史搜索结果
支持单条或批量删除
