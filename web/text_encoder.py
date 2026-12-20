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
        """Provided: Look up word vectors and add the learned positions."""
        # Step 1: Gather one 512-feature vector per token; [B,77,512].
        words = self.embedding[tokens]

        # Step 2: Add positions by broadcasting over the batch axis.
        return words + self.position

    def __call__(self, tokens):
        """TODO-07: Pool the EOT text token and return unit vectors; [B,512]."""
        # Step 1: Look up word vectors and add positions; [B,77,512]. (provided)
        x = self.embed(tokens)

        # 12 层依次跑，每层都打开 causal：第 i 个位置只能看见 0..i。
        # 这样 EOT 就能“读到”它前面整句话。文本塔是 8 个头，宽度 512。
        for block in self.blocks:
            x = block(x, causal=True)

        # Step 3: Apply feature normalization to all output tokens; [B,77,512]. (provided)
        x = self.post_norm(x)

        # 每个样本去找第一个 EOT（49407）。EOT 是最大编号，所以哪里最大哪里就是它。
        # 用循环而不是直接取第 77 列：句子短的时候 EOT 出现在中间，后面全是 0。
        eot_positions = [int(np.argmax(row)) for row in tokens]

        # 按每个样本自己的 EOT 位置取那一行，再堆成一批。[B,77,512] -> [B,512]
        pooled = np.stack([x[i, position] for i, position in enumerate(eot_positions)], axis=0)

        # Step 6: Project pooled vectors into the shared space; [B,512]. [TODO-07]
        # text_projection 是 [in,out]，不要转置。[B,512] -> [B,512]
        output = pooled @ self.projection

        # Step 7: Sum squared features, then take sqrt for row lengths; [B,1]. (provided)
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # Step 8: Clamp lengths below 1e-12 with boolean indexing. (provided)
        lengths[lengths < 1e-12] = 1e-12

        # Step 9: Divide each vector by its length using broadcasting; [B,512]. (provided)
        return output / lengths
