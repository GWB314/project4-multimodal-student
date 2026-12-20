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
        """课程提供：只加载微调好的 OpenCLIP 参数和原始 BPE。"""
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
        """TODO-08：比较归一化后的图像 / 文本向量；返回 [N,M]。"""
        # 第 1 步：转置文本向量；[M,512] -> [512,M]。（课程提供）
        transposed = texts.T

        # 两边都已经单位化，所以点积就是余弦相似度，不用再除长度。
        # [N,512] @ [512,M] -> [N,M]，第 i 行第 j 列就是第 i 张图和第 j 段文字的相似度。
        return images @ transposed

    def contrastive_loss(self, images, texts):
        """TODO-09：对 B 对样本求图到文 / 文到图两个方向交叉熵的平均值。"""
        # 先拿余弦相似度，配对样本落在对角线上。[B,512] 与 [B,512] -> [B,B]
        scores = images @ texts.T

        # 第 2 步：对可学习的逆温度参数取指数。（课程提供）
        scale = np.exp(self.weights['logit_scale'])

        # 乘上温度系数把相似度放大成 logits，让 softmax 变得更“尖锐”。[B,B]
        logits = scores * scale

        # 第 4 步：处理两个检索方向（循环骨架由课程提供）。
        # 两个方向中，第 i 行的正确候选都是第 i 列。
        losses = []
        for direction in (logits, logits.T):
            # 第 5 步：每行减去自己的最大值，保证数值稳定。（课程提供）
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
        """课程提供：用 Python 稳定的列表排序给候选排名。"""
        # 第 1 步：用标准 range / list 生成候选下标。
        order = list(range(len(scores)))

        # 第 2 步：按分数从高到低排序；稳定排序让同分项保持原顺序。
        order.sort(key=lambda index: -float(scores[index]))

        # 第 3 步：返回整数下标；order[:5] 就是前五名。
        return np.array(order, dtype='int64')
