# Task-04 · Image-to-Image Translation with cGAN (pix2pix)

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.23.0
matplotlib>=3.6.0
Pillow>=9.0.0
```

Install everything at once:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy matplotlib Pillow
```

---

## Project Structure

```
Task-4/
├── pix2pix_cgan.py            ← standalone training / inference script
├── Task04_pix2pix_cGAN.ipynb  ← interactive Jupyter notebook walkthrough
├── requirements.txt
├── README.md
│
├── data/                      ← dataset (auto-created on download)
│   └── facades/
│       ├── train/             ← 400 paired images
│       ├── val/               ←  100 paired images
│       └── test/              ←  106 paired images
│
└── output_pix2pix/            ← auto-created during training
    ├── samples/               ← visual grids saved every N epochs
    ├── checkpoints/           ← model weights (.pth files)
    ├── plots/                 ← loss curve PNGs
    └── history.json           ← full training history
```

---

## Quick-Start

### 1 · Download a dataset

```bash
# via the script
python pix2pix_cgan.py --mode download --dataset facades

# available datasets: facades | maps | edges2shoes | edges2handbags | night2day
```

### 2 · Train

```bash
# default: 200 epochs, batch=1, 256×256, GPU auto-detected
python pix2pix_cgan.py --mode train --data_dir data/facades

# custom options
python pix2pix_cgan.py \
    --mode train \
    --data_dir    data/facades \
    --epochs      200 \
    --batch_size  4 \
    --lr          2e-4 \
    --lambda_l1   100 \
    --ngf         64 \
    --ndf         64 \
    --norm        batch \
    --output_dir  output_pix2pix \
    --sample_interval 5

# resume from a checkpoint
python pix2pix_cgan.py --mode train --resume latest
```

### 3 · Evaluate on test set

```bash
python pix2pix_cgan.py --mode test --data_dir data/facades --checkpoint best
```

### 4 · Translate a single image

```bash
python pix2pix_cgan.py --mode demo \
    --input_image  my_facade.jpg \
    --output_image my_facade_translated.png \
    --checkpoint   best
```

---

## Architecture

### Generator: U-Net

The generator follows an **encoder-decoder** architecture with **skip connections**.  
Skip connections copy encoder features directly to the corresponding decoder layer,  
preserving spatial detail that would otherwise be lost through downsampling.

```
Input (3 × 256 × 256)
│
Encoder:
  enc1 →  64 ch  (128×128)
  enc2 → 128 ch  ( 64× 64)
  enc3 → 256 ch  ( 32× 32)
  enc4 → 512 ch  ( 16× 16)
  enc5 → 512 ch  (  8×  8)
  enc6 → 512 ch  (  4×  4)
  enc7 → 512 ch  (  2×  2)
  enc8 → 512 ch  (  1×  1)  ← bottleneck
│
Decoder (+ skip):
  dec1 ← enc8 + [skip: enc7]  →  512 ch  (  2×  2)
  dec2 ← dec1 + [skip: enc6]  →  512 ch  (  4×  4)
  dec3 ← dec2 + [skip: enc5]  →  512 ch  (  8×  8)
  dec4 ← dec3 + [skip: enc4]  →  512 ch  ( 16× 16)
  dec5 ← dec4 + [skip: enc3]  →  256 ch  ( 32× 32)
  dec6 ← dec5 + [skip: enc2]  →  128 ch  ( 64× 64)
  dec7 ← dec6 + [skip: enc1]  →   64 ch  (128×128)
final ← dec7                  →    3 ch  (256×256) + Tanh
│
Output (3 × 256 × 256)  ∈ [-1, 1]
```

### Discriminator: PatchGAN

Instead of judging the whole image, PatchGAN classifies **local 70×70 patches**.  
This encourages sharp, realistic textures at every spatial location.

```
Input: concat([source, target/fake])  →  (6 × 256 × 256)
  layer 1 → 64  ch (128×128)  [no norm]
  layer 2 → 128 ch ( 64× 64)
  layer 3 → 256 ch ( 32× 32)
  layer 4 → 512 ch ( 30× 30)  [stride=1]
  final   →   1 ch ( 30× 30)  [logit map]
```

Each of the 30×30 output cells covers a 70×70 receptive field.

---

## Loss Functions

| Loss | Formula | Weight |
|------|---------|--------|
| **Discriminator** | `0.5 × [BCE(D(x,y), 1) + BCE(D(x,G(x)), 0)]` | 1.0 |
| **Generator adversarial** | `BCE(D(x, G(x)), 1)` | 1.0 |
| **Generator L1** | `‖y − G(x)‖₁` | λ = 100 |
| **Generator total** | `L_adv + λ × L_L1` | — |

---

## Key Hyperparameters

| Parameter | Default | Notes |
|-----------|---------|-------|
| `epochs` | 200 | 100 constant LR + 100 linear decay |
| `batch_size` | 1 | Paper uses 1 |
| `lr` | 2×10⁻⁴ | Adam with β₁=0.5, β₂=0.999 |
| `lambda_l1` | 100 | Weight for L1 reconstruction |
| `ngf` / `ndf` | 64 | Base channels for G / D |
| `image_size` | 256 | Spatial resolution |
| `norm` | batch | Use `instance` for single-image tasks |

---

## Reference

> Isola, P., Zhu, J.Y., Zhou, T., & Efros, A.A. (2017).  
> *Image-to-Image Translation with Conditional Adversarial Networks.*  
> CVPR 2017. https://arxiv.org/abs/1611.07085
