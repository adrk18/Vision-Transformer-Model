# Vision Transformer (ViT) from Scratch

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A from-scratch PyTorch implementation of the Vision Transformer from
**[An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)**
(Dosovitskiy et al., ICLR 2021), with a training and evaluation pipeline for **MNIST, Fashion-MNIST and
CIFAR-10**, **attention-map visualizations** that show which image patches drive each prediction, and an
**interactive Streamlit app** for exploring the model.

**MNIST: 98.41% test accuracy** with a 206K-parameter ViT trained from scratch in under 9 minutes on an Apple M2.

![Attention rollout and last-layer [CLS] attention for one test image per class](results/mnist/attention_maps.png)

Every component (patch embedding, `[CLS]` token, positional embeddings, Query/Key/Value multi-head
self-attention, LayerNorm, residual encoder blocks, MLP head) is written by hand, without `timm` or
`nn.MultiheadAttention`. Unit tests check the hand-written layers against PyTorch's reference implementations.

---

## Highlights

- **Image tokenization**: images are split into non-overlapping `P x P` patches and linearly projected to tokens ([`vit/patch_embedding.py`](vit/patch_embedding.py)).
- **`[CLS]` token + learnable positional embeddings** ([`vit/model.py`](vit/model.py)).
- **Multi-head self-attention** with explicit Q/K/V projections that returns its attention weights for analysis ([`vit/attention.py`](vit/attention.py)).
- **Pre-norm Transformer encoder** with LayerNorm (implemented from scratch), residual connections, GELU MLP and stochastic depth ([`vit/encoder.py`](vit/encoder.py), [`vit/layers.py`](vit/layers.py)).
- **Training pipeline**: YAML configs, train/validation/test split, AdamW with warm-up + cosine schedule, label smoothing, gradient clipping, augmentation, best-checkpoint selection; runs on CUDA, Apple Silicon (MPS) or CPU.
- **Interpretability** ([`vit/visualization.py`](vit/visualization.py)), with overlays rendered in **OpenCV**:
  - attention rollout and last-layer `[CLS]` attention maps
  - per-layer, per-head attention
  - positional-embedding similarity (paper Fig. 7, centre)
  - mean attention distance vs. depth (paper Fig. 7, right)
- **Evaluation**: test accuracy, per-class accuracy, confusion matrix, misclassified examples.
- **Interactive app** ([`app.py`](app.py), Streamlit): classify test images or your own uploads, and explore attention by layer, by head and from any query patch to all other patches.
- **Step-by-step notebook** that builds the whole model from a blank notebook ([`notebooks/`](notebooks/vit_from_scratch_walkthrough.ipynb)).
- **18 unit tests**, including equivalence with `nn.MultiheadAttention` and `nn.LayerNorm`, and conv patch embedding vs. an explicit linear projection.

---

## Architecture

```mermaid
flowchart LR
    A["Image<br/>(B, C, H, W)"] --> B["Split into P x P patches<br/>+ linear projection<br/>(B, N, D)"]
    B --> C["Prepend [CLS] token<br/>(B, N+1, D)"]
    C --> D["+ positional<br/>embedding"]
    D --> E["Transformer encoder<br/>x L blocks"]
    E --> F["LayerNorm<br/>take [CLS]"]
    F --> G["MLP head<br/>(B, classes)"]
```

Each encoder block is pre-norm (paper Eq. 2 and 3):

```text
z' = z + MSA(LayerNorm(z))        # multi-head self-attention + residual
z  = z' + MLP(LayerNorm(z'))      # feed-forward network      + residual
```

Inside multi-head self-attention, for each head:

```text
Q = z W_q,  K = z W_k,  V = z W_v
A = softmax(Q K^T / sqrt(d_head))        # (N+1) x (N+1) attention matrix
head = A V                                # heads concatenated, then mixed by W_o
```

### Shapes through the network (MNIST config)

| Stage | Shape | Notes |
|---|---|---|
| Input image | `(B, 1, 28, 28)` | |
| Patchify, 4x4 patches | `(B, 49, 16)` | 7x7 grid, each patch flattened to 4·4·1 |
| Linear projection | `(B, 49, 64)` | implemented as `Conv2d(k=4, s=4)` |
| Prepend `[CLS]` | `(B, 50, 64)` | |
| Add positional embedding | `(B, 50, 64)` | learnable, one vector per position |
| 6 x encoder block | `(B, 50, 64)` | 4 heads, head dim 16, MLP hidden 128 |
| LayerNorm, take `[CLS]` | `(B, 64)` | |
| MLP head | `(B, 10)` | class logits |

### Model configurations

| Config | Dataset | Image | Patch | Tokens | Dim | Depth | Heads | MLP | Params | Augmentation |
|---|---|---|---|---|---|---|---|---|---|---|
| [`mnist.yaml`](configs/mnist.yaml) | MNIST | 28x28x1 | 4 | 49+1 | 64 | 6 | 4 | 128 | 206K | affine jitter |
| [`fashion_mnist.yaml`](configs/fashion_mnist.yaml) | Fashion-MNIST | 28x28x1 | 4 | 49+1 | 128 | 6 | 4 | 256 | 805K | crop + flip |
| [`cifar10.yaml`](configs/cifar10.yaml) | CIFAR-10 | 32x32x3 | 4 | 64+1 | 192 | 6 | 3 | 384 | 1.8M | crop + flip + TrivialAugment + RandomErasing |

---

## Project structure

```text
Vision-Transformer-Model/
├── vit/                        # the library
│   ├── patch_embedding.py      # patchify / unpatchify, PatchEmbedding
│   ├── attention.py            # MultiHeadSelfAttention (Q, K, V)
│   ├── layers.py               # LayerNorm, MLP, DropPath (stochastic depth)
│   ├── encoder.py              # TransformerEncoderBlock (pre-norm + residuals)
│   ├── model.py                # VisionTransformer ([CLS], positional embedding, head)
│   ├── data.py                 # MNIST / Fashion-MNIST / CIFAR-10 loaders and augmentation
│   ├── engine.py               # train / evaluate loops, AdamW, warm-up + cosine schedule
│   ├── visualization.py        # attention rollout, OpenCV overlays, analysis plots
│   └── utils.py                # seeding, device selection, config and checkpoint I/O
├── configs/                    # one YAML per experiment
├── checkpoints/mnist/best.pt   # trained MNIST model (98.41% test accuracy)
├── notebooks/
│   └── vit_from_scratch_walkthrough.ipynb
├── tests/test_vit.py           # unit tests
├── train.py                    # train + validate, then test with the best checkpoint
├── evaluate.py                 # test metrics, confusion matrix, misclassified examples
├── visualize.py                # attention maps and embedding analysis
├── predict.py                  # classify your own image (OpenCV preprocessing)
├── app.py                      # interactive Streamlit explorer
└── results/                    # metrics (JSON) and figures written by the scripts
```

---

## Getting started

```bash
git clone https://github.com/adrk18/Vision-Transformer-Model.git
cd Vision-Transformer-Model
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                     # 18 tests
```

Datasets are downloaded automatically to `data/` the first time they are needed.

**A trained MNIST model is included** (`checkpoints/mnist/best.pt`, 98.41% test accuracy), so the
Streamlit app, `evaluate.py`, `visualize.py` and `predict.py` work right after cloning, with no training needed:

```bash
streamlit run app.py
python predict.py --checkpoint checkpoints/mnist/best.pt --image my_digit.jpg
```

### Train

```bash
python train.py --config configs/mnist.yaml
python train.py --config configs/fashion_mnist.yaml
python train.py --config configs/cifar10.yaml

# any setting can be overridden from the command line
python train.py --config configs/cifar10.yaml --epochs 50 --batch-size 256 --device cuda
```

`train.py` keeps the checkpoint with the best **validation** accuracy, evaluates it **once** on the held-out
test set, and writes `checkpoints/<experiment>/best.pt` and `results/<experiment>/{history.json, summary.json, training_curves.png}`.

### Evaluate

```bash
python evaluate.py --checkpoint checkpoints/mnist/best.pt
```

Writes `metrics.json` (overall and per-class accuracy, confusion matrix), `confusion_matrix.png` and `misclassified.png`.

### Visualize attention

```bash
python visualize.py --checkpoint checkpoints/mnist/best.pt
```

| Figure | What it shows |
|---|---|
| `patch_tokenization.png` | the image, its patch grid, and the resulting token sequence |
| `attention_maps.png` | one test image per class with attention rollout and last-layer `[CLS]` attention |
| `attention_heads.png` | `[CLS]` attention of every head in every layer |
| `positional_embedding_similarity.png` | cosine similarity between learned positional embeddings |
| `attention_distance.png` | mean attention distance of each head vs. depth |

### Predict on your own image

```bash
python predict.py --checkpoint checkpoints/mnist/best.pt --image my_digit.jpg
```

For MNIST models the photo is converted to MNIST format with OpenCV (grayscale, inversion, Otsu
thresholding, bounding-box crop, resize into a 20x20 box, centre-of-mass centring on a 28x28 canvas). The
script prints the top-k predictions and saves an attention overlay next to the input.

### Interactive explorer (Streamlit)

```bash
streamlit run app.py
```

Opens a local web app (http://localhost:8501) that loads any trained checkpoint in `checkpoints/`
(the included MNIST model works out of the box):

- pick a test image (or a random one), or upload your own photo
- predicted class, confidence and the probability of every class
- attention rollout overlay, with adjustable opacity
- **Layers and heads**: `[CLS]` attention of every head in any layer
- **Patch-to-patch attention**: choose a query patch and see which patches it attends to, per layer and head
- **Patch tokens**: the patch grid, the resulting token sequence and the tensor shape at every stage
- **Positional embeddings**: similarity of the learned position vectors

---

## Results

| Dataset | Params | Best val acc | Test acc | Epochs | Training time |
|---|---|---|---|---|---|
| MNIST | 206K | 98.00% | **98.41%** | 15 | 8.8 min (Apple M2, MPS) |
| Fashion-MNIST | 805K | – | – | 30 | not yet trained |
| CIFAR-10 | 1.8M | – | – | 100 | not yet trained |

The test set is used once, with the checkpoint that had the best validation accuracy. All numbers and
figures are written to `results/<experiment>/` by `train.py`, `evaluate.py` and `visualize.py`.

### MNIST

**Training curves.** Validation accuracy is higher than training accuracy because augmentation (random
rotation, shift and scaling) and dropout are applied only during training.

![Training and validation loss and accuracy](results/mnist/training_curves.png)

**Per-class test accuracy** ranges from 97.25% (digit 4) to 99.21% (digit 1).

<p align="center">
  <img src="results/mnist/confusion_matrix.png" width="520" alt="Confusion matrix on the MNIST test set">
</p>

**Patch tokenization.** Each 28x28 digit becomes a sequence of 49 patch tokens.

![Image, patch grid and token sequence](results/mnist/patch_tokenization.png)

**Learned positional embeddings.** The embeddings are learned as 49 independent vectors with no 2D
structure built in, yet each position ends up most similar to positions in the same row and column:
the model learns the image's 2D layout from data, as reported in the paper.

<p align="center">
  <img src="results/mnist/positional_embedding_similarity.png" width="520" alt="Cosine similarity of positional embeddings">
</p>

**Attention distance.** On this small 7x7 grid, almost every head attends broadly across the image in every
layer, close to the distance expected from uniform attention. The paper's large models trained on large
datasets also develop *local* heads in early layers; this small model trained on MNIST does not.

<p align="center">
  <img src="results/mnist/attention_distance.png" width="480" alt="Mean attention distance per head and layer">
</p>

Per-head attention for every layer: [`results/mnist/attention_heads.png`](results/mnist/attention_heads.png).
Misclassified test examples: [`results/mnist/misclassified.png`](results/mnist/misclassified.png).

---

## Implementation notes

- **Patch embedding = linear projection.** `Conv2d(kernel_size=P, stride=P)` applies one shared linear
  map to every non-overlapping patch, so it is identical to `nn.Linear(P*P*C, D)` on flattened patches,
  and faster. `test_patch_embedding_conv_equals_linear_projection` checks this.
- **Fused Q/K/V.** One `Linear(D, 3D)` produces queries, keys and values for all heads, reshaped to
  `(3, B, heads, N, d_head)`. The packing matches `nn.MultiheadAttention`, so outputs and attention weights
  agree to 1e-5 when the weights are shared.
- **Pre-norm blocks** (LayerNorm before attention and before the MLP) train more stably than the original
  post-norm Transformer, and are what ViT uses.
- **No weight decay** on biases, LayerNorm parameters, the `[CLS]` token or positional embeddings.
- **Stochastic depth** grows linearly from 0 in the first block to `drop_path_rate` in the last.
- **Small data, small patches.** The paper's ViT-B/16 uses 16x16 patches on 224x224 images (196 tokens).
  On 28x28 and 32x32 images, 4x4 patches give a comparable sequence length (49 or 64 tokens).
- **Why ViT needs augmentation on CIFAR-10.** ViT has no built-in locality or translation equivariance, so
  on small datasets it relies on augmentation and regularization to learn what a CNN gets from its architecture.

---

## References

1. A. Dosovitskiy et al., [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929), ICLR 2021.
2. A. Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), NeurIPS 2017.
3. S. Abnar and W. Zuidema, [Quantifying Attention Flow in Transformers](https://arxiv.org/abs/2005.00928), ACL 2020 (attention rollout).
4. G. Huang et al., [Deep Networks with Stochastic Depth](https://arxiv.org/abs/1603.09382), ECCV 2016.
5. Lecture: [Vision Transformer from scratch](https://youtu.be/ZRo74xnN2SI) (Transformers for Vision series).

## License

[MIT](LICENSE)
