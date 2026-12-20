"""用实际项目数据生成报告用的三张插图，尺寸按报告版面设置。"""

import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from clip import CLIP

ROOT = Path(__file__).resolve().parent
FIG = ROOT.parent / 'overleaf' / 'figs'
FIG.mkdir(parents=True, exist_ok=True)

model = CLIP()
gallery = json.load((ROOT / 'demo_data' / 'cases.json').open(encoding='utf-8'))['gallery']
images = np.concatenate([model.encode_image(ROOT / 'demo_data' / row['image']) for row in gallery])
texts = model.encode_text([row['text'] for row in gallery])


def picture(relative, width=760):
    with Image.open(ROOT / 'demo_data' / relative) as handle:
        image = handle.convert('RGB')
        ratio = width / image.width
        image = image.resize((width, max(1, int(image.height * ratio))))
    return image


# 图 1：文字查询的检索结果（前五名）。
fig = plt.figure(figsize=(7.0, 2.35), dpi=200)
grid = fig.add_gridspec(1, 5, width_ratios=[1.05, 1, 1, 1, 1], wspace=0.10, top=0.88, bottom=0.08)

query_text = 'a panda relaxing at the chengdu research base'
query_feature = model.encode_text(query_text)
scores = model.similarity(images, query_feature)[:, 0]
order = np.argsort(-scores)

ax = fig.add_subplot(grid[0, 0])
ax.imshow(picture(gallery[order[0]]['image']))
ax.set_xticks([]); ax.set_yticks([])
ax.set_title('text query\n"a panda relaxing..."', fontsize=7)
ax.set_xlabel(f'top-1  cosine {scores[order[0]]:.3f}', fontsize=6.2)

for position, index in enumerate(order[1:5], start=1):
    ax = fig.add_subplot(grid[0, position])
    ax.imshow(picture(gallery[index]['image']))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'#{position + 1}  {scores[index]:.3f}', fontsize=6.5)
    ax.set_xlabel(gallery[index]['caption'][:26] + '...', fontsize=4.6)

fig.suptitle('Query "a panda relaxing at the chengdu research base" ranked against ten stored image features', fontsize=8)
fig.savefig(FIG / 'fig1_retrieval.png', bbox_inches='tight')
plt.close(fig)

# 图 2：同一查询在图库全部 10 条候选上的得分条形图。
# 这张图在报告里只占约 0.58 倍行宽，所以标签用短主题名，字号按最终打印宽度设置。
subjects = {
    0: 'Naomi Watts',
    1: 'ice creams',
    2: 'Mary Todd Lincoln',
    3: 'maternity shop',
    4: 'migratory birds',
    5: 'The Athletic',
    6: '1948 Tucker 48',
    7: 'panda',
    8: 'Michelangelo',
    9: 'painting conservator',
}
labels = [subjects[int(i)] for i in order]
values = [float(scores[i]) for i in order]
fig, ax = plt.subplots(figsize=(3.75, 3.0), dpi=300)
bars = ax.barh(range(len(values))[::-1], values, color='#4C72B0', height=0.62)
ax.set_yticks(range(len(values))[::-1])
ax.set_yticklabels(labels, fontsize=7.6)
ax.set_xlim(0, max(values) * 1.18)
ax.set_xlabel('cosine similarity', fontsize=7.6)
ax.tick_params(axis='x', labelsize=7.0)
for bar, value in zip(bars, values):
    ax.text(value + 0.004, bar.get_y() + bar.get_height() / 2, f'{value:.3f}',
            va='center', fontsize=6.6, color='#333333')
ax.set_title('Scores for the panda query', fontsize=8.2)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / 'fig2_scores.png', bbox_inches='tight')
plt.close(fig)

# 图 3：配对与打乱批次的 CLIP 损失对比。
rng = np.random.default_rng(0)
aligned = model.contrastive_loss(images, texts)
shuffled_values = []
for _ in range(8):
    permutation = rng.permutation(len(texts))
    shuffled_values.append(model.contrastive_loss(images, texts[permutation]))

fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=200)
ax.bar([0], [aligned], color='#4C72B0', width=0.5, label='matched pairs')
ax.bar([1], [float(np.mean(shuffled_values))], color='#C44E52', width=0.5,
       yerr=[float(np.std(shuffled_values))], capsize=3, label='shuffled pairs')
ax.set_xticks([0, 1])
ax.set_xticklabels(['matched', 'shuffled'], fontsize=7)
ax.set_ylabel('symmetric CLIP loss', fontsize=7)
ax.tick_params(axis='y', labelsize=6)
ax.set_yscale('log')
ax.set_title('Loss separates the right pairing from a wrong one', fontsize=7.5)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / 'fig3_loss.png', bbox_inches='tight')
plt.close(fig)

print('aligned loss   :', f'{aligned:.3e}')
print('shuffled mean  :', f'{np.mean(shuffled_values):.3f}', 'std', f'{np.std(shuffled_values):.3e}')
for name in ('fig1_retrieval.png', 'fig2_scores.png', 'fig3_loss.png'):
    print(name, (FIG / name).stat().st_size // 1024, 'KB')
