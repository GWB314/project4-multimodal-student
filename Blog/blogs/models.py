"""Data model for the blog.

The assignment names exactly one table, BlogPost, with four fields.
"""

from django.contrib.auth.models import User
from django.db import models


class BlogPost(models.Model):
    """One article.

    text is unique so the same article is never stored twice: if a title is
    edited, the post is still recognised by its body and updated instead of
    being added as a second record.
    """

    title = models.CharField(max_length=200)
    text = models.TextField(unique=True)
    date_added = models.DateTimeField(auto_now_add=True)
    owner = models.ForeignKey(User, on_delete=models.CASCADE)

    class Meta:
        ordering = ['-date_added']

    def __str__(self):
        return self.title
