from django.contrib import admin

from .models import BlogPost


@admin.register(BlogPost)
class BlogPostAdmin(admin.ModelAdmin):
    list_display = ('title', 'owner', 'date_added')
    list_filter = ('owner',)
    search_fields = ('title', 'text')
    readonly_fields = ('date_added',)
