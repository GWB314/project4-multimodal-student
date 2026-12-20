# P4 · NumPy 图文编码与检索

用 NumPy 复现真实 OpenCLIP ViT-B/32 的图像塔和文本塔，再拿两边的向量做图文检索。
不依赖 PyTorch，不需要 GPU，也不需要联网。

## 这份作业交了什么

| 目录 / 文件 | 内容 |
| --- | --- |
| `project4-multimodal-student/` | **课程原始学生包，未作任何改动**（可用于对照） |
| `_work/` | 完工后的 P4 代码：`image_encoder.py`、`text_encoder.py`、`clip.py` 已补全 |
| `web/` | 图文检索网页（FastAPI + NumPy），把上面的编码器接成可视化界面 |
| `_work/test.py` | 课程自带的检查脚本，十案例全部通过 |
| `overleaf/` | 报告源码 `main.tex` 和它引用的三张图 `figs/` |
| `截图证据/` | 网页运行时的三张截图（首页、文搜图、图搜文） |

## 环境

Windows 11，Python 3.12，只用 NumPy 和 Pillow 跑模型；网页部分另外需要 FastAPI 和 Uvicorn。

本机把虚拟环境放在仓库上一级：`FInal_project\.venv`。下面的命令都从这个仓库根目录
（`GitHub提交\`）起步。

```powershell
cd C:\Users\huawei\Desktop\FInal_project\GitHub提交
..\.venv\Scripts\python.exe -m pip install -r project4-multimodal-student\requirements.txt
..\.venv\Scripts\python.exe -m pip install -r web\requirements.txt
```

如果是在别的机器上克隆这个仓库，把上面的 `..\.venv\Scripts\python.exe` 换成你自己的
`python` 即可。

## 准备课程数据（克隆后必做）

作业要求不重交大文件，所以仓库里没有 `openclip.npz`（约 600 MB 的完整图文权重）。
从课程发放的 `project4-学生版.zip` 解压出 `project4-multimodal-student\`，把权重复制到两处
（检查脚本和网页各用一份）：

```powershell
# 把 $course 换成你实际解压出来的目录
$course = "C:\Users\huawei\Downloads\project4-学生版\project4-multimodal-student"
Copy-Item "$course\openclip.npz" _work\openclip.npz
Copy-Item "$course\openclip.npz" web\openclip.npz
```

`demo_data\`（十张图、`cases.json`、`reference.npz`）已经在仓库里，不需要复制。
`data.csv` 是原始 20,000 条记录，放在 `_work\data.csv` 和
`project4-multimodal-student\data.csv`（体积原因未提交），运行检查并不需要它。
原学生包里的 `openclip.npz` 也可以直接拿来用。

## 怎么运行

### 1. 数值检查（作业要求的核心）

```powershell
cd C:\Users\huawei\Desktop\FInal_project\GitHub提交\_work
..\..\.venv\Scripts\python.exe -B test.py --check
```

期望输出：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921941561216954e-05
T2I-01 .. T2I-05  PASS
I2T-01 .. I2T-05  PASS
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

单条查询：

```powershell
..\..\.venv\Scripts\python.exe -B test.py --text "a person riding a bicycle"
..\..\.venv\Scripts\python.exe -B test.py --image "demo_data\images\n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
..\..\.venv\Scripts\python.exe -B test.py --text "a basketball player" --output results
```

### 2. 网页（文搜图 / 图搜文）

```powershell
cd C:\Users\huawei\Desktop\FInal_project\GitHub提交\web
..\..\.venv\Scripts\python.exe -m uvicorn app:app --port 8765
```

打开 <http://127.0.0.1:8765/>。首次启动需要约 40 秒：要把十张图编码一遍并缓存下来。

- **英文文字**：默认查询 `a panda relaxing at the chengdu research base`，返回五张图按余弦相似度排序；
  `a bowl of ice cream`、`migratory birds flying over a field`、`a 1948 Tucker 48` 也各自命中对应图片。
- **上传图片**：传任意本地图片，返回最接近的五条已有英文 caption。

每次检索后，页面会用 Matplotlib 画出得分条形图：一根柱对应图库中的一条候选，按余弦相似度从高到低排列。
图库索引在首次启动时建立，并保存为 `web\gallery.json`（图片路径 + caption）和
`web\gallery_features.npz`（每行的图像、文本两组 512 维特征）；之后的启动直接读取这两个文件。

页面布局和部分中文提示语沿用课程演示页（课件视频）；后端编码、图库索引、检索和得分图为本人实现。

报告插图由 `web\report_figs.py` 生成，直接写入 `overleaf\figs\`：

```powershell
cd C:\Users\huawei\Desktop\FInal_project\GitHub提交\web
..\..\.venv\Scripts\python.exe report_figs.py
```

## 实现了什么（45 处 TODO）

| TODO | 文件 / 方法 | 关键点 |
| --- | --- | --- |
| 01 | `ImageEncoder.patchify` | `[B,3,224,224]` → `[B,49,3072]`，两次 reshape 中间夹一次 transpose |
| 02 | `MultiHeadAttention.split_heads` | 特征轴切成 `(head, head_dim)`，再把头轴挪到 token 前面 |
| 03 | `MultiHeadAttention.__call__` | QKV 投影、`k.transpose(0,1,3,2)`、缩放点积、softmax、多头合并、输出投影 |
| 04 | `TransformerBlock.__call__` | 两次残差，第二次加在 `residual` 上而不是 `x` 上 |
| 05 | `ImageEncoder.embed` | 无偏置的块投影、CLS 拼接、位置编码广播相加 |
| 06 | `ImageEncoder.__call__` | CLS 池化、post-Norm、投影到 512、单位化 |
| 07 | `TextEncoder.__call__` | 12 层因果注意力，取第一个 EOT（49407）那一行做池化 |
| 08 | `CLIP.similarity` | 单位向量点积即余弦相似度，`[N,512] @ [512,M] -> [N,M]` |
| 09 | `CLIP.contrastive_loss` | 对称交叉熵：`log(Σexp) − 正确项`，两个方向取平均 |

## 三个容易写错的地方

1. **`k` 是四维的，不能写 `.T`。** `.T` 会把四个轴全反过来，
   `[B,H,L,64]` 变成 `[64,L,H,B]`，矩阵乘直接报维度错。只能 `transpose(0,1,3,2)`。
2. **文本池化要找第一个 EOT，不是取第 77 列。** 短句子的 EOT 出现在中间，
   后面全是填充 0。EOT 是词表最大编号，所以 `np.argmax` 一找就到。
3. **`visual.proj` 和 `text_projection` 都是 `[in,out]`，不要转置。**
   而注意力、MLP 的权重是 `[out,in]`，必须转置。这两种存法在同一个模型里并存。

## 数值结果

| 项目 | 结果 |
| --- | --- |
| 图像向量 vs 教师 FP32 参考 | 最大绝对误差 `3.707e-07`，`allclose(rtol=5e-4, atol=5e-5)` 通过 |
| 文本向量 vs 参考 | 通过 |
| 向量范数 | 全部为 1.0 |
| 对称 CLIP 损失（10 对） | `1.29e-05` |
| 同一批配对打乱后的损失（8 次均值 ± 标准差） | `21.9 ± 2.5`（与配对损失相差六个数量级，说明损失确实在区分对错） |
| 十案例检索 | 10/10 |

## 已知限制

- 只有十条演示数据，不能代表整个数据集上的检索准确率。
- 首次启动要编码十张图，约 40 秒；之后启动读取保存好的 `gallery_features.npz`，每次查询只做一次编码和一次点积。
- 编码器一次性把整个 batch 放进内存，更大的批量需要分块。
