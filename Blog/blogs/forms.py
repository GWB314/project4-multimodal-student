"""Two separate forms: one to create a post, one to edit it.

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
