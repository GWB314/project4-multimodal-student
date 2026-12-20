"""Multimodal retrieval web app built on the Project 4 encoders.

Run from this directory:
    ..\.venv\Scripts\python.exe -m uvicorn app:app --port 8765

The page offers the two tabs shown in the course demo:
    * text search  - type words, get photos ranked by cosine similarity
    * image search - upload a photo, get the closest captions in the gallery
"""

import base64
import io
import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile
from pydantic import BaseModel
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

from clip import CLIP

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / 'demo_data'

app = FastAPI(title='NumPy CLIP - image and text retrieval')
templates = Jinja2Templates(directory=str(ROOT / 'templates'))
(ROOT / 'outputs').mkdir(exist_ok=True)
app.mount('/outputs', StaticFiles(directory=str(ROOT / 'outputs')), name='outputs')

# The model is loaded once, then reused for every request.
model = CLIP()
with (DEMO / 'cases.json').open(encoding='utf-8') as handle:
    GALLERY = json.load(handle)['gallery']

# Every gallery row gets its image and text feature computed once at start-up,
# which is the "store one 512-number row per photo-caption pair" idea.
IMAGE_FEATURES = np.concatenate([model.encode_image(DEMO / row['image']) for row in GALLERY])
TEXT_FEATURES = model.encode_text([row['text'] for row in GALLERY])


def thumbnail(relative_path, width=520):
    """Return a small data URL so the page does not need a static file route."""
    with Image.open(DEMO / relative_path) as picture:
        picture = picture.convert('RGB')
        ratio = width / picture.width
        picture = picture.resize((width, max(1, int(picture.height * ratio))))
        buffer = io.BytesIO()
        picture.save(buffer, format='JPEG', quality=82)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()


THUMBS = {row['image']: thumbnail(row['image']) for row in GALLERY}


def top_k(scores, k, exclude=None):
    """Rank candidates by descending score and return row indices."""
    order = np.argsort(-np.asarray(scores))
    picked = [int(index) for index in order if index != exclude]
    return picked[:k]


def rows_from(indices, scores):
    return [
        {
            'rank': position + 1,
            'score': f'{float(scores[index]):.4f}',
            'caption': GALLERY[index]['caption'],
            'headline': GALLERY[index]['headline'],
            'file': Path(GALLERY[index]['image']).name,
            'thumb': THUMBS[GALLERY[index]['image']],
        }
        for position, index in enumerate(indices)
    ]


def render(request, template, **context):
    base = {
        'request': request,
        'model': 'OpenCLIP ViT-B/32 (fine-tuned, NumPy, CPU)',
        'gallery_size': len(GALLERY),
        'charts': CHART_FILES,
    }
    base.update(context)
    return templates.TemplateResponse(request, template, base)


CHART_FILES = [
    ('logistic_regions.png', 'Project 2 - logistic regression: predicted regions and the measured flowers'),
    ('forest_regions.png', 'Project 2 - random forest: the same frame, staircase boundaries'),
    ('logistic_probabilities.png', 'Project 2 - probability of each species, logistic regression'),
    ('forest_probabilities.png', 'Project 2 - probability panels, random forest'),
    ('boundary_3d.png', 'Project 2 - the P(virginica) = 0.5 plane in three features'),
    ('probability_3d.png', 'Project 2 - 1,815 probes coloured by P(virginica)'),
    ('replay_states.png', 'Project 2 - seven saved states replayed from training'),
]


@app.get('/', response_class=HTMLResponse)
def index(request: Request, tab: str = 'text'):
    mode = 'image' if tab == 'image' else 'text'
    placeholder = '' if mode == 'image' else 'a dog playing on the beach'
    return render(request, 'index.html', mode=mode, results=None, query=placeholder, elapsed=None)


@app.post('/search/text', response_class=HTMLResponse)
def search_text(request: Request, query: str = Form(''), k: str = Form('5')):
    query = (query or '').strip()
    k = int(k or 5)
    if not query:
        return render(request, 'index.html', mode='text', results=[], query='', elapsed=0.0,
                      error='Type something first.')
    query_feature = model.encode_text(query)
    scores = model.similarity(IMAGE_FEATURES, query_feature)[:, 0]
    indices = top_k(scores, k)
    return render(request, 'index.html', mode='text', results=rows_from(indices, scores),
                  query=query, elapsed=0.0, scores=[float(scores[i]) for i in indices])


@app.post('/search/image', response_class=HTMLResponse)
def search_image(request: Request, upload: UploadFile = File(...), k: str = Form('5')):
    k = int(k or 5)
    raw = upload.file.read()
    temporary = ROOT / 'uploads'
    temporary.mkdir(exist_ok=True)
    saved = temporary / (Path(upload.filename or 'upload.jpg').name)
    saved.write_bytes(raw)

    query_feature = model.encode_image(saved)
    scores = model.similarity(query_feature, TEXT_FEATURES)[0]
    indices = top_k(scores, k)
    preview = thumbnail(saved, width=360).replace(str(ROOT), '')
    return render(request, 'index.html', mode='image', results=rows_from(indices, scores),
                  query=upload.filename or 'uploaded image', elapsed=0.0,
                  preview=preview, scores=[float(scores[i]) for i in indices])


@app.get('/health')
def health():
    return {'status': 'ok', 'gallery': len(GALLERY), 'features': list(IMAGE_FEATURES.shape)}
