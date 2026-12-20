import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08: Compare normalized image/text vectors; return [N,M]."""
        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
        transposed = texts.T

        # 两边都已经单位化，所以点积就是余弦相似度，不用再除长度。
        # [N,512] @ [512,M] -> [N,M]，第 i 行第 j 列就是第 i 张图和第 j 段文字的相似度。
        return images @ transposed

    def contrastive_loss(self, images, texts):
        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs."""
        # 先拿余弦相似度，配对样本落在对角线上。[B,512] 与 [B,512] -> [B,B]
        scores = images @ texts.T

        # Step 2: Exponentiate the learned inverse-temperature parameter. (provided)
        scale = np.exp(self.weights['logit_scale'])

        # 乘上温度系数把相似度放大成 logits，让 softmax 变得更“尖锐”。[B,B]
        logits = scores * scale

        # Step 4: Process both retrieval directions (loop scaffold provided).
        # For either direction, row i's correct candidate is column i.
        losses = []
        for direction in (logits, logits.T):
            # Step 5: Subtract each row's maximum for numerical stability. (provided)
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max

            # 取指数后每行的分母：所有候选的权重之和。[B,B] -> [B]
            total = np.exp(shifted).sum(axis=1)

            # -log(正确项的概率) = log(所有候选取指数之和) - 正确项的 shifted 值。
            # 正确项就是第 i 行的第 i 列，所以用 np.diagonal 取对角线。[B]
            row_loss = np.log(total) - np.diagonal(shifted)

            # 这一方向所有样本的平均损失，是一个标量。
            losses.append(row_loss.mean())

        # 两个方向取平均，返回 Python 的 float，不是 0 维数组。
        return float((losses[0] + losses[1]) / 2)

    def rank(self, scores):
        """Provided: Rank candidates using Python's stable basic list sorting."""
        # Step 1: Create candidate indices using the standard range/list functions.
        order = list(range(len(scores)))

        # Step 2: Sort indices by descending score; stable ties keep original order.
        order.sort(key=lambda index: -float(scores[index]))

        # Step 3: Return integer indices; order[:5] gives Top-5.
        return np.array(order, dtype='int64')
