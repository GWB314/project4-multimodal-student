"""Build the Django "Blog" project and its "blogs" app on disk.

Creates the layout the Project 3 brief asks for:
    Blog/
      manage.py
      blog/settings.py, urls.py, wsgi.py, asgi.py
      blogs/models.py, forms.py, views.py, urls.py, admin.py
      blogs/templates/blogs/*.html
      requirements.txt
      README.md

Run with:  python _scaffold_blog.py <target-dir>
"""

import sys
from pathlib import Path

TARGET = Path(sys.argv[1]).resolve()

FILES = {}

FILES['manage.py'] = '''#!/usr/bin/env python
"""Django's command-line utility for administrative tasks."""
import os
import sys


def main():
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'blog.settings')
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Couldn't import Django. Are you sure it's installed and "
            "available on your PYTHONPATH environment variable? Did you "
            "forget to activate a virtual environment?"
        ) from exc
    execute_from_command_line(sys.argv)


if __name__ == '__main__':
    main()
'''

FILES['blog/__init__.py'] = ''

FILES['blog/settings.py'] = '''"""Django settings for the Blog project (Project 3)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# 本地开发用的密钥；提交作业时不需要改成环境变量。
SECRET_KEY = 'django-insecure-project3-blog-local-development-only'

# 作业要求访客不用登录就能看文章，所以这里保持允许所有主机。
DEBUG = True
ALLOWED_HOSTS = ['*']

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'blogs',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'blog.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'blog.wsgi.application'

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'Asia/Shanghai'
USE_I18N = True
USE_TZ = True

STATIC_URL = 'static/'
MEDIA_URL = 'media/'
MEDIA_ROOT = BASE_DIR / 'media'

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# 登录相关页面的跳转，编辑文章前要登录。
LOGIN_URL = 'login'
LOGIN_REDIRECT_URL = 'home'
LOGOUT_REDIRECT_URL = 'home'
'''

FILES['blog/urls.py'] = '''from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.contrib.auth import views as auth_views
from django.urls import include, path

urlpatterns = [
    path('admin/', admin.site.urls),
    path('accounts/login/', auth_views.LoginView.as_view(template_name='blogs/login.html'), name='login'),
    path('accounts/logout/', auth_views.LogoutView.as_view(), name='logout'),
    path('', include('blogs.urls')),
]

urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
'''

FILES['blog/wsgi.py'] = '''import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'blog.settings')

application = get_wsgi_application()
'''

FILES['blog/asgi.py'] = '''import os

from django.core.asgi import get_asgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'blog.settings')

application = get_asgi_application()
'''

FILES['blogs/__init__.py'] = ''

FILES['blogs/apps.py'] = '''from django.apps import AppConfig


class BlogsConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'blogs'
'''

FILES['blogs/models.py'] = '''"""Data model for the blog.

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
'''

FILES['blogs/forms.py'] = '''"""Two separate forms: one to create a post, one to edit it.

Both are plain ModelForms with exactly the two fields a reader types,
title and text. The new-post form is backed by the assignment's own
BlogPost model; the edit form is bound to the existing record.
"""

from django import forms

from .models import BlogPost


class NewPostForm(forms.ModelForm):
    """New post: enter a title and text, save one post owned by the user."""

    class Meta:
        model = BlogPost
        fields = ['title', 'text']
        widgets = {
            'title': forms.TextInput(attrs={'placeholder': 'Post title'}),
            'text': forms.Textarea(attrs={'rows': 10, 'placeholder': 'Write the article here...'}),
        }


class EditPostForm(forms.ModelForm):
    """Edit post: load the existing title and text, update that same post."""

    class Meta:
        model = BlogPost
        fields = ['title', 'text']
        widgets = {
            'title': forms.TextInput(attrs={'placeholder': 'Post title'}),
            'text': forms.Textarea(attrs={'rows': 10}),
        }
'''

FILES['blogs/views.py'] = '''"""Views: everything in this file is route + logic, no styling."""

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.shortcuts import get_object_or_404, redirect, render

from .forms import EditPostForm, NewPostForm
from .models import BlogPost


def home(request):
    """Public homepage: introduction plus every post, newest first."""
    posts = BlogPost.objects.all().order_by('-date_added')
    return render(request, 'blogs/home.html', {'posts': posts})


def post_detail(request, post_id):
    """One post, full text. Guests can read everything."""
    post = get_object_or_404(BlogPost, id=post_id)
    return render(request, 'blogs/post_detail.html', {'post': post})


@login_required
def new_post(request):
    """New post. login_required sends guests to the sign-in page."""
    if request.method == 'POST':
        form = NewPostForm(request.POST)
        if form.is_valid():
            post = form.save(commit=False)
            post.owner = request.user
            post.save()
            messages.success(request, 'Post published.')
            return redirect('post_detail', post_id=post.id)
    else:
        form = NewPostForm()
    return render(request, 'blogs/post_form.html', {'form': form, 'mode': 'new'})


@login_required
def edit_post(request, post_id):
    """Edit post.

    The owner check runs before the form is processed: a signed-in user who
    did not write this post is refused immediately, without being able to
    read or change anything through this view.
    """
    post = get_object_or_404(BlogPost, id=post_id)

    if post.owner != request.user:
        raise PermissionDenied('You can only edit your own posts.')

    if request.method == 'POST':
        form = EditPostForm(request.POST, instance=post)
        if form.is_valid():
            form.save()
            messages.success(request, 'Post updated.')
            return redirect('post_detail', post_id=post.id)
    else:
        form = EditPostForm(instance=post)
    return render(request, 'blogs/post_form.html', {'form': form, 'mode': 'edit', 'post': post})
'''

FILES['blogs/urls.py'] = '''from django.urls import path

from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('post/<int:post_id>/', views.post_detail, name='post_detail'),
    path('post/new/', views.new_post, name='new_post'),
    path('post/<int:post_id>/edit/', views.edit_post, name='edit_post'),
]
'''

FILES['blogs/admin.py'] = '''from django.contrib import admin

from .models import BlogPost


@admin.register(BlogPost)
class BlogPostAdmin(admin.ModelAdmin):
    list_display = ('title', 'owner', 'date_added')
    list_filter = ('owner',)
    search_fields = ('title', 'text')
    readonly_fields = ('date_added',)
'''

FILES['blogs/templates/blogs/base.html'] = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{% block title %}My Blog{% endblock %}</title>
    <style>
        :root {
            --ink: #1f2328;
            --muted: #656d76;
            --rule: #e3e6ea;
            --accent: #2f5fd0;
            --bg: #ffffff;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
            color: var(--ink);
            background: var(--bg);
            line-height: 1.65;
        }
        header {
            border-bottom: 1px solid var(--rule);
            background: #fff;
        }
        .wrap { max-width: 760px; margin: 0 auto; padding: 0 20px; }
        .bar { display: flex; align-items: center; justify-content: space-between; height: 60px; }
        .brand { font-weight: 700; font-size: 18px; color: var(--ink); text-decoration: none; }
        .bar a.plain { color: var(--muted); text-decoration: none; margin-left: 16px; font-size: 14px; }
        .bar a.plain:hover { color: var(--accent); }
        main { padding: 36px 0 64px; }
        .author { display: flex; gap: 16px; align-items: center; margin-bottom: 32px; }
        .avatar {
            width: 64px; height: 64px; border-radius: 50%;
            background: #eef2ff; color: var(--accent);
            display: flex; align-items: center; justify-content: center;
            font-size: 24px; font-weight: 700; flex: none;
        }
        .author h1 { margin: 0 0 4px; font-size: 22px; }
        .author p { margin: 0; color: var(--muted); font-size: 14px; }
        .post {
            padding: 20px 0;
            border-bottom: 1px solid var(--rule);
        }
        .post h2 { margin: 0 0 6px; font-size: 19px; }
        .post h2 a { color: var(--ink); text-decoration: none; }
        .post h2 a:hover { color: var(--accent); }
        .meta { color: var(--muted); font-size: 13px; margin: 0 0 8px; }
        .excerpt { margin: 0 0 10px; color: #3b4149; }
        .actions a { font-size: 13px; color: var(--accent); text-decoration: none; margin-right: 12px; }
        .button, button {
            display: inline-block;
            background: var(--accent);
            color: #fff;
            border: 0;
            border-radius: 8px;
            padding: 10px 18px;
            font-size: 14px;
            cursor: pointer;
            text-decoration: none;
        }
        form p { margin: 0 0 16px; }
        label { display: block; font-size: 13px; color: var(--muted); margin-bottom: 6px; }
        input[type=text], input[type=password], textarea {
            width: 100%;
            padding: 10px 12px;
            border: 1px solid var(--rule);
            border-radius: 8px;
            font: inherit;
            font-size: 14px;
        }
        textarea { resize: vertical; }
        .messages { list-style: none; padding: 0; margin: 0 0 20px; }
        .messages li {
            background: #f0f7f0; border: 1px solid #cfe6cf; color: #24572b;
            padding: 10px 14px; border-radius: 8px; font-size: 14px;
        }
        .card { border: 1px solid var(--rule); border-radius: 12px; padding: 28px; }
        .muted { color: var(--muted); font-size: 13px; }
    </style>
</head>
<body>
<header>
    <div class="wrap bar">
        <a class="brand" href="{% url 'home' %}">Gu Weibin's Blog</a>
        <nav>
            {% if user.is_authenticated %}
                <a class="plain" href="{% url 'new_post' %}">New post</a>
                <span class="plain">{{ user.username }}</span>
                <form method="post" action="{% url 'logout' %}" style="display:inline">
                    {% csrf_token %}
                    <button type="submit" style="background:none;color:var(--muted);padding:0;font-size:14px;margin-left:16px">Sign out</button>
                </form>
            {% else %}
                <a class="plain" href="{% url 'login' %}">Sign in</a>
            {% endif %}
        </nav>
    </div>
</header>
<main>
    <div class="wrap">
        {% if messages %}
            <ul class="messages">
                {% for message in messages %}<li>{{ message }}</li>{% endfor %}
            </ul>
        {% endif %}
        {% block content %}{% endblock %}
    </div>
</main>
</body>
</html>
'''

FILES['blogs/templates/blogs/home.html'] = '''{% extends 'blogs/base.html' %}

{% block title %}Gu Weibin's Blog{% endblock %}

{% block content %}
<section class="author">
    <div class="avatar">GW</div>
    <div>
        <h1>Gu Weibin</h1>
        <p>I write about machine learning, NumPy implementation details, and the Python class projects.</p>
    </div>
</section>

{% if user.is_authenticated %}
    <p style="margin-bottom:24px"><a class="button" href="{% url 'new_post' %}">Write a new post</a></p>
{% endif %}

{% if posts %}
    {% for post in posts %}
        <article class="post">
            <h2><a href="{% url 'post_detail' post_id=post.id %}">{{ post.title }}</a></h2>
            <p class="meta">{{ post.date_added|date:"F j, Y" }} &middot; {{ post.owner.username }}</p>
            <p class="excerpt">{{ post.text|truncatewords:28 }}</p>
            <div class="actions">
                <a href="{% url 'post_detail' post_id=post.id %}">Read the full text</a>
                {% if user.is_authenticated and post.owner == user %}
                    <a href="{% url 'edit_post' post_id=post.id %}">Edit</a>
                {% endif %}
            </div>
        </article>
    {% endfor %}
{% else %}
    <p class="muted">No posts yet. Sign in and write the first one.</p>
{% endif %}
{% endblock %}
'''

FILES['blogs/templates/blogs/post_detail.html'] = '''{% extends 'blogs/base.html' %}

{% block title %}{{ post.title }}{% endblock %}

{% block content %}
<p class="meta"><a href="{% url 'home' %}" style="color:var(--muted);text-decoration:none">&larr; All posts</a></p>
<h1 style="font-size:26px;margin:8px 0 6px">{{ post.title }}</h1>
<p class="meta">{{ post.date_added|date:"F j, Y" }} &middot; {{ post.owner.username }}</p>
<div style="margin:20px 0;white-space:pre-wrap">{{ post.text }}</div>
{% if user.is_authenticated and post.owner == user %}
    <p><a class="button" href="{% url 'edit_post' post_id=post.id %}">Edit this post</a></p>
{% endif %}
{% endblock %}
'''

FILES['blogs/templates/blogs/post_form.html'] = '''{% extends 'blogs/base.html' %}

{% block title %}{% if mode == 'new' %}New post{% else %}Edit post{% endif %}{% endblock %}

{% block content %}
<div class="card">
    <h1 style="font-size:22px;margin:0 0 20px">{% if mode == 'new' %}Write a new post{% else %}Edit post{% endif %}</h1>
    <form method="post">
        {% csrf_token %}
        {% if form.non_field_errors %}
            <p class="muted" style="color:#b3261e">{{ form.non_field_errors }}</p>
        {% endif %}
        {% for field in form %}
            <p>
                <label for="{{ field.id_for_label }}">{{ field.label }}</label>
                {{ field }}
                {% if field.errors %}<span class="muted" style="color:#b3261e">{{ field.errors|striptags }}</span>{% endif %}
            </p>
        {% endfor %}
        <button type="submit">{% if mode == 'new' %}Publish{% else %}Save changes{% endif %}</button>
        <a class="plain" href="{% url 'home' %}" style="margin-left:14px;color:var(--muted);text-decoration:none;font-size:14px">Cancel</a>
    </form>
</div>
{% endblock %}
'''

FILES['blogs/templates/blogs/login.html'] = '''{% extends 'blogs/base.html' %}

{% block title %}Sign in{% endblock %}

{% block content %}
<div class="card" style="max-width:380px">
    <h1 style="font-size:22px;margin:0 0 20px">Sign in</h1>
    <form method="post">
        {% csrf_token %}
        {% if form.non_field_errors %}
            <p class="muted" style="color:#b3261e">{{ form.non_field_errors|striptags }}</p>
        {% endif %}
        <p>
            <label for="id_username">Username</label>
            <input type="text" name="username" id="id_username" autofocus required>
        </p>
        <p>
            <label for="id_password">Password</label>
            <input type="password" name="password" id="id_password" required>
        </p>
        <button type="submit">Sign in</button>
    </form>
    <p class="muted" style="margin-top:18px">Guests can read every post without signing in.</p>
</div>
{% endblock %}
'''

FILES['requirements.txt'] = '''Django>=5,<7
'''

FILES['.gitignore'] = '''__pycache__/
*.py[cod]
db.sqlite3
.venv/
media/
outputs/
'''

for relative, content in FILES.items():
    target = TARGET / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding='utf-8')
    print('wrote', relative)

print('done ->', TARGET)
