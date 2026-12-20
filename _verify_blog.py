"""Drive the Project 3 blog with Django's test client and save evidence.

Every row of the access-rules slide is checked here:
    guest reads  -> 200
    guest posts  -> redirected to sign-in
    owner edits  -> saved
    other user   -> refused
    admin        -> page works
"""

import os
import re
import sys
from pathlib import Path

BLOG = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BLOG))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'blog.settings')

import django  # noqa: E402

django.setup()

from django.core import management  # noqa: E402
from django.test import Client  # noqa: E402

from blogs.models import BlogPost  # noqa: E402

results = []


def show(page):
    """Print the readable text of a page so the log proves what was rendered."""
    text = re.sub(r'<style.*?</style>', ' ', page, flags=re.S)
    text = re.sub(r'<[^>]+>', '\n', text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return ' | '.join(lines[:14])


def check(label, condition, detail=''):
    results.append((label, bool(condition)))
    mark = 'PASS' if condition else 'FAIL'
    print(f'[{mark}] {label}' + (f'  -- {detail}' if detail else ''))


mina_post = BlogPost.objects.filter(owner__username='mina').first()
kai_post = BlogPost.objects.filter(owner__username='kai').first()
print('posts in database:', BlogPost.objects.count())

# 1. guest reads the homepage
guest = Client()
home = guest.get('/')
check('guest opens homepage', home.status_code == 200, f'status {home.status_code}')
body = home.content.decode()
check('homepage lists every post', all(p.title in body for p in BlogPost.objects.all()))

# 2. guest opens a full post
detail = guest.get(f'/post/{mina_post.id}/')
check('guest reads a full post', detail.status_code == 200 and mina_post.text[:60] in detail.content.decode())

# 3. guest tries to add a post -> sign-in required
add = guest.get('/post/new/')
check('guest cannot open the new-post form', add.status_code == 302 and '/accounts/login/' in add['Location'],
      f'{add.status_code} -> {add.get("Location")}')

# 4. guest tries to edit my post -> sign-in required
edit_guest = guest.get(f'/post/{mina_post.id}/edit/')
check('guest cannot open the edit form', edit_guest.status_code == 302,
      f'{edit_guest.status_code} -> {edit_guest.get("Location")}')

# 5. Mina signs in and publishes a post
mina = Client()
check('mina signs in', mina.login(username='mina', password='BlogDemo2026'))
new_title = 'A short note on plotting decision regions'
new_text = ('When the picture is built from class IDs, every boundary is an interpolated '
            'step between two grid points. The staircase is a property of the drawing, '
            'not of the model, which is why a denser grid makes the same edge look smooth.')
publish = mina.post('/post/new/', {'title': new_title, 'text': new_text}, follow=True)
check('mina publishes a post', publish.status_code == 200 and BlogPost.objects.filter(title=new_title).exists())
published = BlogPost.objects.get(title=new_title)
check('the new post belongs to mina', published.owner.username == 'mina', published.owner.username)

# 6. Mina edits the title of her own post -> same record, new title
edited_title = 'A short note on why decision boundaries look jagged'
save = mina.post(f'/post/{published.id}/edit/', {'title': edited_title, 'text': new_text}, follow=True)
published.refresh_from_db()
check('mina edits her own post', save.status_code == 200 and published.title == edited_title)
check('the edit updated the same record', BlogPost.objects.filter(text=new_text).count() == 1)

# 7. Kai tries to edit Mina's post -> refused
kai = Client()
check('kai signs in', kai.login(username='kai', password='BlogDemo2026'))
refused = kai.get(f'/post/{published.id}/edit/')
check("kai cannot open mina's edit form", refused.status_code == 403, f'status {refused.status_code}')
refused_post = kai.post(f'/post/{published.id}/edit/',
                        {'title': 'Hijacked title', 'text': 'Hijacked body'})
published.refresh_from_db()
check("kai's attempt changed nothing",
      refused_post.status_code == 403 and published.title == edited_title,
      f'status {refused_post.status_code}')
check("kai's own post is still editable by him",
      kai.get(f'/post/{kai_post.id}/edit/').status_code == 200)

# 8. admin site renders the post list
admin_client = Client()
admin_client.login(username='gwb', password='BlogAdmin2026')
admin_page = admin_client.get('/admin/blogs/blogpost/')
check('admin lists the posts', admin_page.status_code == 200 and edited_title in admin_page.content.decode())

# evidence files
home_html = guest.get('/').content.decode()
(OUT / '01_homepage_public.html').write_text(home_html, encoding='utf-8')
(OUT / '02_post_full_text.html').write_text(guest.get(f'/post/{published.id}/').content.decode(), encoding='utf-8')
(OUT / '03_edit_saved.html').write_text(save.content.decode(), encoding='utf-8')
(OUT / '04_other_user_refused.html').write_text(refused.content.decode(), encoding='utf-8')
(OUT / '05_admin_post_list.html').write_text(admin_page.content.decode(), encoding='utf-8')

print()
print('--- homepage text ---')
print(show(home_html))
print()
print('--- other user refused page ---')
print(show(refused.content.decode()))

passed = sum(1 for _, ok in results if ok)
print()
print(f'{passed}/{len(results)} checks passed')
sys.exit(0 if passed == len(results) else 1)
