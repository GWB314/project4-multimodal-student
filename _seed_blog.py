"""Create the two demo accounts and the two starter posts for Project 3.

Run from the Blog directory with the project virtualenv:
    python ..\\_seed_blog.py
"""

import os
import sys
from pathlib import Path

BLOG = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(BLOG))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'blog.settings')

import django  # noqa: E402

django.setup()

from django.contrib.auth.models import User  # noqa: E402

from blogs.models import BlogPost  # noqa: E402

PASSWORD = 'BlogDemo2026'

SEED = [
    ('mina', [
        ('Why I rebuilt a vision encoder in plain NumPy',
         'The first project asked for an OpenCLIP image tower without PyTorch. '
         'The whole model is a single feed-forward chain, so the only real work was '
         'moving array shapes around. The two places that cost me the most time were '
         'the patch grid and the attention transpose.\n\n'
         'For the patches, twenty-two-four has to be split into seven groups of thirty-two '
         'on both spatial axes before the two grid axes move in front of the channel axis. '
         'Skip the transpose and the array still has the right shape, but the values sit in '
         'the wrong places, which a shape check cannot see.\n\n'
         'For attention, the key tensor is four-dimensional. The short .T syntax reverses '
         'all four axes, so I had to name the last two explicitly. Every later error I hit '
         'that week came from that same habit.'),
    ]),
    ('kai', [
        ('Drawing a classifier instead of describing it',
         'The second project was about showing what a fitted classifier actually predicts. '
         'Nineteen thousand probes give a clean picture of the decision regions, and the '
         'probability panels say how confident the model is in each corner of the plane.\n\n'
         'Two classifiers that score almost the same on validation can look completely '
         'different on the picture. One draws straight lines, the other draws rectangles, '
         'and the reader can see the difference immediately. That is the value of the figure '
         'over the accuracy number.'),
    ]),
]

for username, posts in SEED:
    user, created = User.objects.get_or_create(username=username)
    if created:
        user.set_password(PASSWORD)
        user.save()
    for title, text in posts:
        post, made = BlogPost.objects.get_or_create(text=text, defaults={'title': title, 'owner': user})
        print(('created' if made else 'kept   '), username, '->', post.title)

print('total posts:', BlogPost.objects.count())
