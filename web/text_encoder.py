import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight'] # [49408,512]
        self.position = weights['positional_embedding']    # [77,512]
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']       # [512,512]

    def embed(self, tokens):
        """课程提供：查词向量并加上可学习的位置编码。"""
        # 第 1 步：为每个 token 取一条 512 维的词向量；[B,77,512]。
        words = self.embedding[tokens]

        # 第 2 步：沿 batch 轴广播，加上位置编码。
        return words + self.position

    def __call__(self, tokens):
        """TODO-07：池化出 EOT 文本 token 的位置并返回单位向量；[B,512]。"""
        # 第 1 步：查词向量并加上位置编码；[B,77,512]。（课程提供）
        x = self.embed(tokens)

        # 12 层依次跑，每层都打开 causal：第 i 个位置只能看见 0..i。
        # 这样 EOT 就能“读到”它前面整句话。文本塔是 8 个头，宽度 512。
        for block in self.blocks:
            x = block(x, causal=True)

        # 第 3 步：对所有输出 token 做特征归一化；[B,77,512]。（课程提供）
        x = self.post_norm(x)

        # 每个样本去找第一个 EOT（49407）。EOT 是最大编号，所以哪里最大哪里就是它。
        # 用循环而不是直接取第 77 列：句子短的时候 EOT 出现在中间，后面全是 0。
        eot_positions = [int(np.argmax(row)) for row in tokens]

        # 按每个样本自己的 EOT 位置取那一行，再堆成一批。[B,77,512] -> [B,512]
        pooled = np.stack([x[i, position] for i, position in enumerate(eot_positions)], axis=0)

        # 第 6 步：把池化后的向量投影到共享空间；[B,512]。（TODO-07）
        # text_projection 是 [in,out]，不要转置。[B,512] -> [B,512]
        output = pooled @ self.projection

        # 第 7 步：特征平方求和再开根号，得到每行的长度；[B,1]。（课程提供）
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # 第 8 步：用布尔索引把小于 1e-12 的长度截到 1e-12。（课程提供）
        lengths[lengths < 1e-12] = 1e-12

        # 第 9 步：用广播把每个向量除以自己的长度；[B,512]。（课程提供）
        return output / lengths
