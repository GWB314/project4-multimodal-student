"""Multimodal retrieval web app built on the Project 4 encoders.

Run from this directory:
    ..\..\.venv\Scripts\python.exe -m uvicorn app:app --port 8765

The page offers the two tabs shown in the course demo:
    * text search  - type words, get photos ranked by cosine similarity
    * image search - upload a photo, get the closest captions in the gallery

The layout and page wording follow the course demo page; the encoder calls,
gallery index, scoring and on-page Matplotlib chart are implemented here.
"""

import base64
import io
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image

from clip import CLIP

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / 'demo_data'
GALLERY_JSON = ROOT / 'gallery.json'
FEATURES_NPZ = ROOT / 'gallery_features.npz'
MAX_UPLOAD = 8 * 1024 * 1024          # 8 MB
DEFAULT_QUERY = 'a panda relaxing at the chengdu research base'

app = FastAPI(title='NumPy CLIP - image and text retrieval')
templates = Jinja2Templates(directory=str(ROOT / 'templates'))

# The model is loaded once, then reused for every request.
model = CLIP()


def load_gallery():
    """Load the stored gallery index, or build and save it from demo_data.

    One row of the gallery stores one photo-caption pair together with its
    two 512-number vectors: gallery.json keeps img/text, gallery_features.npz
    keeps the image and text features.
    """
    with (DEMO / 'cases.json').open(encoding='utf-8') as handle:
        source = json.load(handle)['gallery']

    if GALLERY_JSON.exists() and FEATURES_NPZ.exists():
        stored = json.loads(GALLERY_JSON.read_text(encoding='utf-8'))
        with np.load(FEATURES_NPZ) as data:
            image_features = data['image_features']
            text_features = data['text_features']
        if (stored == source
                and image_features.shape[0] == len(source) == text_features.shape[0]):
            return stored, image_features, text_features

    image_features = np.concatenate([model.encode_image(DEMO / row['image']) for row in source])
    text_features = model.encode_text([row['text'] for row in source])
    GALLERY_JSON.write_text(json.dumps(source, ensure_ascii=False, indent=1), encoding='utf-8')
    np.savez_compressed(FEATURES_NPZ, image_features=image_features, text_features=text_features)
    return source, image_features, text_features


GALLERY, IMAGE_FEATURES, TEXT_FEATURES = load_gallery()


def thumbnail(path, width=520):
    """Return a small data URL so the page does not need a static file route."""
    with Image.open(path) as picture:
        picture = picture.convert('RGB')
        ratio = width / picture.width
        picture = picture.resize((width, max(1, int(picture.height * ratio))))
        buffer = io.BytesIO()
        picture.save(buffer, format='JPEG', quality=82)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()


THUMBS = {row['image']: thumbnail(DEMO / row['image']) for row in GALLERY}


def top_k(scores, k):
    """Rank candidates by descending score and return row indices."""
    return [int(index) for index in np.argsort(-np.asarray(scores))[:k]]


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


def score_chart(scores):
    """Draw one horizontal bar per gallery row, the same display as Project 2."""
    scores = np.asarray(scores)
    order = np.argsort(-scores)
    labels = [GALLERY[index]['caption'][:44] + ('...' if len(GALLERY[index]['caption']) > 44 else '')
              for index in order]
    values = [float(scores[index]) for index in order]

    fig, ax = plt.subplots(figsize=(7.2, 3.5), dpi=130)
    bars = ax.barh(range(len(values))[::-1], values, color='#4C72B0', height=0.62)
    ax.set_yticks(range(len(values))[::-1])
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlim(0, max(values) * 1.15)
    ax.set_xlabel('cosine similarity', fontsize=7.5)
    ax.tick_params(axis='x', labelsize=6.5)
    for bar, value in zip(bars, values):
        ax.text(value + 0.004, bar.get_y() + bar.get_height() / 2, f'{value:.3f}',
                va='center', fontsize=6)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight')
    plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def render(request, template, **context):
    base = {
        'request': request,
        'model': 'OpenCLIP ViT-B/32 (fine-tuned, NumPy, CPU)',
        'gallery_size': len(GALLERY),
    }
    base.update(context)
    return templates.TemplateResponse(request, template, base)


@app.get('/', response_class=HTMLResponse)
def index(request: Request, tab: str = 'text'):
    mode = 'image' if tab == 'image' else 'text'
    query = '' if mode == 'image' else DEFAULT_QUERY
    return render(request, 'index.html', mode=mode, results=None, query=query, elapsed=None)


@app.post('/search/text', response_class=HTMLResponse)
def search_text(request: Request, query: str = Form(''), k: str = Form('5')):
    query = (query or '').strip()
    k = int(k or 5)
    if not query:
        return render(request, 'index.html', mode='text', results=None, query='',
                      elapsed=None, error='Type something first.')
    started = time.perf_counter()
    query_feature = model.encode_text(query)
    scores = model.similarity(IMAGE_FEATURES, query_feature)[:, 0]
    elapsed = time.perf_counter() - started
    indices = top_k(scores, k)
    return render(request, 'index.html', mode='text', results=rows_from(indices, scores),
                  query=query, elapsed=elapsed, chart=score_chart(scores),
                  scores=[float(scores[i]) for i in indices])


@app.post('/search/image', response_class=HTMLResponse)
def search_image(request: Request, upload: UploadFile = File(...), k: str = Form('5')):
    k = int(k or 5)
    raw = upload.file.read()
    if len(raw) > MAX_UPLOAD:
        return render(request, 'index.html', mode='image', results=None, query='',
                      elapsed=None, error='That image is larger than 8 MB. Choose a smaller one.')
    temporary = ROOT / 'uploads'
    temporary.mkdir(exist_ok=True)
    saved = temporary / (Path(upload.filename or 'upload.jpg').name)
    saved.write_bytes(raw)

    started = time.perf_counter()
    try:
        query_feature = model.encode_image(saved)
    except Exception:
        return render(request, 'index.html', mode='image', results=None, query='',
                      elapsed=None, error='Could not read that image. Use a JPEG or PNG file.')
    scores = model.similarity(query_feature, TEXT_FEATURES)[0]
    elapsed = time.perf_counter() - started
    indices = top_k(scores, k)
    preview = thumbnail(saved, width=360)
    return render(request, 'index.html', mode='image', results=rows_from(indices, scores),
                  query=upload.filename or 'uploaded image', elapsed=elapsed,
                  preview=preview, chart=score_chart(scores),
                  scores=[float(scores[i]) for i in indices])


@app.get('/health')
def health():
    return {'status': 'ok', 'gallery': len(GALLERY), 'features': list(IMAGE_FEATURES.shape)}
