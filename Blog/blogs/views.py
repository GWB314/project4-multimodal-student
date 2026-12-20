"""Views: everything in this file is route + logic, no styling."""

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
