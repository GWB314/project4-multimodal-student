import math
import numpy as np


class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        """Provided: Normalize each token's features; input/output [B,L,D]."""
        # Step 1: Average the last axis and retain it for broadcasting; [B,L,1].
        mean = x.mean(axis=-1, keepdims=True)

        # Step 2: Subtract the mean from each feature; [B,L,D].
        centered = x - mean

        # Step 3: Average squared deviations to obtain the variance; [B,L,1].
        variance = (centered * centered).mean(axis=-1, keepdims=True)

        # Step 4: Divide by sqrt(variance + 1e-5) to avoid division by zero.
        normalized = centered / np.sqrt(variance + 1e-5)

        # Step 5: Apply the learned scale and bias by broadcasting; [B,L,D].
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight'] # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads                  # 64

    def split_heads(self, x):
        """TODO-02: Split D features into H heads; D=768,H=12 or D=512,H=8."""
        # 一条特征轴切成 (head, head_dim) 两段：相邻的 64 个特征属于同一个头，
        # 直接切不会串。[B,L,D] -> [B,L,H,64]
        batch, tokens, _ = x.shape
        grouped = x.reshape(batch, tokens, self.heads, self.head_dim)

        # 头轴挪到 token 轴前面，每个头各拿一份完整的 token 序列。
        # [B,L,H,64] -> [B,H,L,64]
        return grouped.transpose(0, 2, 1, 3)

    def __call__(self, x, causal=False):
        """TODO-03: Compute H-head attention; input/output [B,L,D]."""
        # 一次矩阵乘算出 Q、K、V 三份。权重按 [out,in] 存，所以要转置。
        # [B,L,D] -> [B,L,3D]
        qkv = x @ self.qkv_weight.T + self.qkv_bias

        # 沿最后一维三等分。[B,L,3D] -> 三个 [B,L,D]
        q, k, v = np.split(qkv, 3, axis=-1)

        # Step 3: Split each array into H heads; [B,L,D] -> [B,H,L,64]. (provided)
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # k 是四维的，不能写 k.T（那会把四个轴全翻过来），只换最后两轴。
        # [B,H,L,64] -> [B,H,64,L]
        k_transposed = k.transpose(0, 1, 3, 2)

        # 每个 token 和每个 token 做点积，再除 sqrt(64)=8 压回合理量级。
        # [B,H,L,64] @ [B,H,64,L] -> [B,H,L,L]
        scale = np.sqrt(np.float32(self.head_dim))
        scores = (q @ k_transposed) / scale

        # Step 6: This OpenCLIP checkpoint has no text padding-key mask. (provided)
        # Causal attention prevents future PAD tokens from affecting the EOT token.

        # Step 7: For causal text attention, hide keys after each query position. (provided)
        # A query at position i can only see keys 0 through i.
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        # 先减每行最大值再取指数，避免 exp 溢出；减掉的是同一行的常数，不影响结果。
        # [B,H,L,L] -> [B,H,L,1]
        row_max = scores.max(axis=-1, keepdims=True)
        shifted = scores - row_max

        # 取指数后每行都是正数。[B,H,L,L]
        weights = np.exp(shifted)

        # 除以每行总和，得到每行加起来等于 1 的注意力系数。[B,H,L,L]
        coefficients = weights / weights.sum(axis=-1, keepdims=True)

        # 每个 token 的输出是所有 value 行的加权和。[B,H,L,L] @ [B,H,L,64] -> [B,H,L,64]
        context = coefficients @ v

        # 把头的顺序换回来，准备拼回特征轴。[B,H,L,64] -> [B,L,H,64]
        merged = context.transpose(0, 2, 1, 3)

        # 各头首尾相接压平成 D。[B,L,H,64] -> [B,L,D]
        joined = merged.reshape(x.shape[0], x.shape[1], self.width)

        # 最后一道输出投影，让各头的信息混在一起。[B,L,D]
        return joined @ self.out_weight.T + self.out_bias

class GELU:
    def __call__(self, x):
        """Provided: Exact OpenCLIP GELU using basic loops and standard-library erf."""
        # Step 1: Flatten the array to visit scalar values with a plain Python loop.
        values = x.reshape(-1)
        activated = []

        # Step 2: Evaluate erf(x/sqrt(2)); math.erf is a Python standard-library function.
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))

        # Step 3: Restore the original shape and float32 dtype.
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)

        # Step 4: Apply GELU(x)=0.5*x*(1+erf(x/sqrt(2))), matching the actual weights.
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'],weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'],weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights,prefix+'.attn',heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        """TODO-04: Connect attention, MLP and residual paths; [B,L,D]."""
        # 进注意力之前先归一化。x 本身留着，后面残差要用。[B,L,D]
        normed = self.norm1(x)

        # 把因果开关原样传下去：图像不用，文本要用。[B,L,D]
        update = self.attention(normed, causal=causal)

        # 第一次残差：加在原始的 x 上，不是加在 normed 上。[B,L,D]
        residual = x + update

        # MLP 之前再归一化一次。[B,L,D]
        u = self.norm2(residual)

        # 升维：D -> 4D。权重按 [out,in] 存，所以要转置。[B,L,D] -> [B,L,4D]
        hidden = u @ self.fc1_weight.T + self.fc1_bias

        # 逐元素过 GELU，形状不变。[B,L,4D]
        activated = self.gelu(hidden)

        # 降维：4D -> D。[B,L,4D] -> [B,L,D]
        mlp_update = activated @ self.fc2_weight.T + self.fc2_bias

        # 第二次残差：加在 residual 上，注意力那部分才能原样带下来。[B,L,D]
        return residual + mlp_update

class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072) # [768,3072]
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']             # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']                           # [768,512]

    def patchify(self, images):
        """TODO-01: Split [B,3,224,224] into forty-nine 32x32 patches; [B,49,3072]."""
        batch, channels, height, width = images.shape

        # 位置表 50 个位置 = 1 个 CLS + 49 个块，所以网格是 7×7，每块 32 像素。
        grid = int(round((self.position.shape[0] - 1) ** 0.5))
        patch = height // grid

        # 两个空间轴各切一刀，轴顺序还没动。[B,3,224,224] -> [B,3,7,32,7,32]
        split = images.reshape(batch, channels, grid, patch, grid, patch)

        # 两个网格轴按行优先挪到前面，正好得到“先左右、再上下”的块顺序。
        # [B,3,7,32,7,32] -> [B,7,7,3,32,32]
        ordered = split.transpose(0, 2, 4, 1, 3, 5)

        # 压成 49 行，每行 3*32*32 = 3072 个值，块内按 C、H、W 排。
        # [B,7,7,3,32,32] -> [B,49,3072]
        return ordered.reshape(batch, grid * grid, channels * patch * patch)

    def embed(self, images):
        """TODO-05: Build visual tokens and add learned positions; [B,50,768]."""
        # Step 1: Turn the pixels into forty-nine patch vectors; [B,49,3072]. (provided)
        patches = self.patchify(images)

        # 块投影没有偏置，但权重按 [out,in] 存，仍要转置。[B,49,3072] -> [B,49,768]
        projected = patches @ self.patch_weight.T

        # Step 3: Repeat the CLS token for every image; [1,1,768] -> [B,1,768]. (provided)
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # CLS 插到第 0 行，49 个块按原顺序跟在后面。[B,1,768] + [B,49,768] -> [B,50,768]
        tokens = np.concatenate((cls, projected), axis=1)

        # 位置表是 [50,768]，沿 batch 轴自动广播，不用给每张图各复制一份。[B,50,768]
        return tokens + self.position

    def __call__(self, images):
        """TODO-06: Return unit-length image vectors; [B,512]."""
        # Step 1: Build patch/CLS embeddings; [B,50,768]. (provided)
        x = self.embed(images)

        # 进 Transformer 之前先归一化。[B,50,768]
        x = self.pre_norm(x)

        # 12 层依次跑，图像不做因果遮挡（causal=False），50 个 token 互相都能看见。
        for block in self.blocks:
            x = block(x)

        # 只留 CLS 那一行，49 个块行全部丢掉。[B,50,768] -> [B,768]
        cls = x[:, 0, :]

        # 过 post-Norm 再投影到 512 维。visual.proj 本来就是 [in,out]，直接乘。
        # [B,768] -> [B,512]
        output = self.post_norm(cls) @ self.projection

        # 算每一行的长度，后面要做单位化。[B,512] -> [B,1]
        lengths = np.sqrt((output * output).sum(axis=-1, keepdims=True))

        # 全零向量会让下一步除零，把过小的长度顶到 1e-12。这是改动数组中若干元素的布尔索引。
        lengths[lengths < 1e-12] = 1e-12

        # 每行除以自己的长度，长度就变成 1，便于后面直接用点积当余弦相似度。[B,512]
        return output / lengths
