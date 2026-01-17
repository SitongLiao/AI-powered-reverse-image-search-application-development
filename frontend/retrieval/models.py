from django.db import models
from django.utils import timezone

class SearchHistory(models.Model):
    """搜索历史记录模型"""
    query_image = models.ImageField(upload_to='query_images/', verbose_name='查询图片')  # 上传的查询图
    search_time = models.DateTimeField(default=timezone.now, verbose_name='搜索时间')
    similarity_threshold = models.FloatField(default=0.1, verbose_name='相似度阈值')  # 调整默认阈值
    result_count = models.IntegerField(default=0, verbose_name='相似图片数量')  # 新增字段

    class Meta:
        verbose_name = '搜索历史'
        verbose_name_plural = '搜索历史'
        ordering = ['-search_time']  # 按搜索时间倒序

    def __str__(self):
        return f'搜索记录 {self.id} - {self.search_time.strftime("%Y-%m-%d %H:%M:%S")}'