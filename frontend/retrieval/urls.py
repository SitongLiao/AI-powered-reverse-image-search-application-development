from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('history/', views.history_list, name='history'),
    # 必须确保 name='delete_history'，这样模板里的 {% url 'delete_history' %} 才能找到
    path('history/delete/<int:history_id>/', views.delete_history, name='delete_history'),
    path('result/<int:history_id>/', views.search_result, name='search_result'),
    path('test/', views.test_model, name='test'),
    path('gallery_serve/<str:filename>', views.serve_gallery_image, name='serve_gallery'),
]