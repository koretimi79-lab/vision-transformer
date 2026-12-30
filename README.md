# Vision transformer from scratch

An image classifier built the way ChatGPT-style models are: cut a photo into patches, treat the patches like words,
and let a transformer work out how they relate. Attention, the transformer blocks and the patch embedding are written
by hand in PyTorch, with no `nn.Transformer`, `nn.MultiheadAttention` or pretrained weights.

**Result:** 82.8% correct on the 10,000 CIFAR-10 test photos (10 classes, so guessing gets 10%), after 53 minutes of
training on a 4-core cloud CPU.

![Demo app](docs/demo.png)

## Results

| Test set, 10,000 photos never used in training | |
|---|---|
| Correct | **82.8%** (± 0.7 points) |
| Right answer in the top two | 92.9% |
| Best class | ship, 90.5% |
| Worst class | cat, 67.9% |

Cats and dogs cause the most trouble: 151 of 1,000 dogs were called cats and 128 of 1,000 cats were called dogs.
The [full table of mistakes](docs/confusion.png) shows every pair.

### What matters, and does a CNN do better?

Four short runs of 15 epochs, identical except for one change each. Scores are on 5,000 validation photos.

| Run | Parameters | Validation | Training photos |
|---|---|---|---|
| Full transformer | 1.81M | 68.0% | 69.7% |
| Without position vectors | 1.79M | 61.7% | 63.3% |
| Without augmentation | 1.81M | 68.2% | 87.6% |
| Plain CNN instead | 1.74M | **89.6%** | 93.4% |

![Validation accuracy by epoch](docs/comparison.png)

- **The CNN wins clearly.** In 15 epochs it beats what the transformer reaches in 60. Convolutions are built to look at
  neighboring pixels; a transformer has to learn that from data, and 45,000 small photos are not much.
- **Positions are worth about 6 points.** Without them the model cannot tell where a patch came from.
- **Augmentation did not raise the score in a run this short**, but it prevented memorizing. Without it, the model is
  19 points better on photos it has seen than on new ones, and its validation loss was already rising by the end.

Each run used one random seed, so differences of a point or so mean nothing.

### Where it looks

The first test photo of each class, with the attention from all blocks combined underneath.

![Attention maps](docs/attention.png)

On the horse it settles on the body. On others, such as the airplane and the cat, much of it lands on the background.
Attention shows where information came from, which is a hint about the answer and not a full explanation of it.

## How it works

```mermaid
flowchart LR
    A[Photo<br>32 x 32] --> B[64 patches<br>4 x 4 pixels]
    B --> C[64 tokens<br>192 numbers each]
    C --> D[Add class token<br>and positions]
    D --> E[6 transformer blocks<br>attention, then MLP]
    E --> F[Read the<br>class token]
    F --> G[10 class scores]
```

| File | What it does |
|---|---|
| `vit/model.py` | The transformer |
| `vit/data.py` | Downloads CIFAR-10, splits it, and augments it (shift, mirror, CutMix) |
| `vit/attention.py` | Turns attention into heat maps |
| `vit/cnn.py` | The CNN used for comparison |
| `train.py` | Training loop: AdamW, warmup and cosine learning rate, label smoothing |
| `evaluate.py` | Test score and figures |
| `app.py` | The demo |

The tests check the hand-written attention against PyTorch's own layer with the same weights, and that shuffling the
patches changes the answer only when the model has position vectors.

## Run it

Needs Python 3.11 or newer. The trained model is included, so the demo works right away:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

streamlit run app.py
pytest
```

To train it yourself (the first run downloads 135 MB):

```bash
python train.py --name check --epochs 1 --limit 5000   # quick check
python train.py --name main --epochs 60                # the full run
cp runs/main/model.pt models/vit.pt                    # use the new model in the demo
python evaluate.py                                     # test score and figures
```

It uses an NVIDIA GPU or an Apple chip if there is one. Add `--bf16` on recent NVIDIA GPUs and Xeon CPUs for faster
16-bit math; the results above used it. The comparison runs add `--epochs 15` and one of `--no-positions`,
`--no-augmentation` or `--cnn`.

## Limits

- It knows ten classes and always picks one, even for a photo of something else.
- It sees 32 x 32 pixels, so uploaded photos lose most of their detail.
- 60 epochs is short for a transformer. Longer training is the first thing to try for a better score.

## Credits

Architecture: Dosovitskiy et al., [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) (2020).
Data: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) by Alex Krizhevsky, from the fast.ai mirror.
