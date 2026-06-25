"""
=============================================================================
Task-04: Image-to-Image Translation with cGAN (pix2pix)
=============================================================================

Implements the pix2pix conditional GAN for paired image-to-image translation.

Architecture:
    - Generator  : U-Net with skip connections (encoder-decoder)
    - Discriminator: PatchGAN (classifies N×N patches as real/fake)

Supported Datasets (auto-download via torchvision / manual):
    - facades    : building facades → segmentation maps
    - cityscapes : driving scenes → segmentation maps
    - maps       : aerial photos ↔ street maps
    - edges2shoes: edge sketches → photo-realistic shoes
    - custom     : any paired dataset you provide

Reference:
    Isola et al., "Image-to-Image Translation with Conditional Adversarial
    Networks", CVPR 2017.  https://arxiv.org/abs/1611.07085

Usage:
    python pix2pix_cgan.py --mode train --dataset facades --epochs 200
    python pix2pix_cgan.py --mode test  --dataset facades --checkpoint best
    python pix2pix_cgan.py --mode demo  --input_image path/to/image.jpg
=============================================================================
"""

import os
import sys
import time
import argparse
import json
from pathlib import Path
from typing import Tuple, Optional, List

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for server/CI
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.utils as vutils

# ─────────────────────────────────────────────────────────────────────────────
# 0.  Reproducibility
# ─────────────────────────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  Dataset
# ─────────────────────────────────────────────────────────────────────────────

class PairedImageDataset(Dataset):
    """
    Loads side-by-side paired images (A|B) used by the official pix2pix datasets.
    Each file contains [input | target] concatenated horizontally.

    Parameters
    ----------
    root_dir   : folder that contains the images (e.g. 'data/facades/train')
    image_size : spatial resolution to resize both halves to
    augment    : enable random horizontal flip + random jitter during training
    direction  : 'AtoB' (left→right) or 'BtoA' (right→left)
    """

    def __init__(
        self,
        root_dir: str,
        image_size: int = 256,
        augment: bool = True,
        direction: str = "AtoB",
    ):
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.augment = augment
        self.direction = direction

        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.image_paths = sorted(
            [p for p in self.root_dir.iterdir() if p.suffix.lower() in extensions]
        )
        if len(self.image_paths) == 0:
            raise FileNotFoundError(f"No images found in {root_dir}")

        # Base transforms applied to each half
        self.resize = T.Resize((image_size, image_size), T.InterpolationMode.BICUBIC)
        self.jitter_size = int(image_size * 1.12)   # 286 when image_size=256
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

    def __len__(self) -> int:
        return len(self.image_paths)

    def _transform(self, img_a: Image.Image, img_b: Image.Image):
        """Apply synchronized augmentation then convert to tensors."""
        # Optional: jitter + random crop
        if self.augment:
            jitter = T.Resize(self.jitter_size, T.InterpolationMode.BICUBIC)
            img_a = jitter(img_a)
            img_b = jitter(img_b)
            # Synchronized random crop
            i, j, h, w = T.RandomCrop.get_params(img_a, (self.image_size, self.image_size))
            img_a = T.functional.crop(img_a, i, j, h, w)
            img_b = T.functional.crop(img_b, i, j, h, w)
            # Synchronized horizontal flip
            if torch.rand(1).item() > 0.5:
                img_a = T.functional.hflip(img_a)
                img_b = T.functional.hflip(img_b)
        else:
            img_a = self.resize(img_a)
            img_b = self.resize(img_b)

        t_a = self.normalize(self.to_tensor(img_a))
        t_b = self.normalize(self.to_tensor(img_b))
        return t_a, t_b

    def __getitem__(self, idx: int):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        w, h = img.size
        half_w = w // 2
        img_a = img.crop((0, 0, half_w, h))       # left  half  → domain A
        img_b = img.crop((half_w, 0, w, h))        # right half  → domain B

        if self.direction == "AtoB":
            source, target = img_a, img_b
        else:
            source, target = img_b, img_a

        source, target = self._transform(source, target)
        return {"source": source, "target": target,
                "path": str(self.image_paths[idx])}


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Building Blocks
# ─────────────────────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Conv → (Norm) → Activation  used in both G and D."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel: int = 4,
        stride: int = 2,
        padding: int = 1,
        norm: str = "batch",        # 'batch' | 'instance' | 'none'
        activation: str = "leaky",  # 'leaky' | 'relu' | 'none'
        bias: bool = False,
    ):
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=bias)
        ]
        if norm == "batch":
            layers.append(nn.BatchNorm2d(out_ch))
        elif norm == "instance":
            layers.append(nn.InstanceNorm2d(out_ch, affine=True))

        if activation == "leaky":
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        elif activation == "relu":
            layers.append(nn.ReLU(inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpConvBlock(nn.Module):
    """TransposeConv → Norm → ReLU  used in the decoder of U-Net."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dropout: bool = False,
        norm: str = "batch",
    ):
        super().__init__()
        layers: List[nn.Module] = [
            nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False),
        ]
        if norm == "batch":
            layers.append(nn.BatchNorm2d(out_ch))
        elif norm == "instance":
            layers.append(nn.InstanceNorm2d(out_ch, affine=True))
        if dropout:
            layers.append(nn.Dropout(0.5))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Generator (U-Net 256×256)
# ─────────────────────────────────────────────────────────────────────────────

class UNetGenerator(nn.Module):
    """
    U-Net generator with 8 levels of encoder-decoder + skip connections.

    Input : (B, 3, 256, 256)  conditioned source image
    Output: (B, 3, 256, 256)  generated target image ∈ [-1, 1]
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 3,
                 ngf: int = 64, norm: str = "batch"):
        super().__init__()
        self.norm = norm

        # ── Encoder ──────────────────────────────────────────────────────────
        # No norm on first encoder layer (paper convention)
        self.enc1  = ConvBlock(in_channels,  ngf*1, norm="none",  activation="leaky")
        self.enc2  = ConvBlock(ngf*1,        ngf*2, norm=norm,     activation="leaky")
        self.enc3  = ConvBlock(ngf*2,        ngf*4, norm=norm,     activation="leaky")
        self.enc4  = ConvBlock(ngf*4,        ngf*8, norm=norm,     activation="leaky")
        self.enc5  = ConvBlock(ngf*8,        ngf*8, norm=norm,     activation="leaky")
        self.enc6  = ConvBlock(ngf*8,        ngf*8, norm=norm,     activation="leaky")
        self.enc7  = ConvBlock(ngf*8,        ngf*8, norm=norm,     activation="leaky")
        self.enc8  = ConvBlock(ngf*8,        ngf*8, norm="none",   activation="leaky")  # bottleneck

        # ── Decoder (dropout on first 3 layers) ──────────────────────────────
        self.dec1  = UpConvBlock(ngf*8,   ngf*8, dropout=True,  norm=norm)   # +skip enc7 → 1024
        self.dec2  = UpConvBlock(ngf*16,  ngf*8, dropout=True,  norm=norm)
        self.dec3  = UpConvBlock(ngf*16,  ngf*8, dropout=True,  norm=norm)
        self.dec4  = UpConvBlock(ngf*16,  ngf*8, norm=norm)
        self.dec5  = UpConvBlock(ngf*16,  ngf*4, norm=norm)
        self.dec6  = UpConvBlock(ngf*8,   ngf*2, norm=norm)
        self.dec7  = UpConvBlock(ngf*4,   ngf*1, norm=norm)

        # Final layer: up-sample to original size → tanh
        self.final = nn.Sequential(
            nn.ConvTranspose2d(ngf*2, out_channels, 4, 2, 1),
            nn.Tanh(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        e6 = self.enc6(e5)
        e7 = self.enc7(e6)
        e8 = self.enc8(e7)

        # Decoder with skip connections (U-Net)
        d1 = self.dec1(e8)
        d2 = self.dec2(torch.cat([d1, e7], dim=1))
        d3 = self.dec3(torch.cat([d2, e6], dim=1))
        d4 = self.dec4(torch.cat([d3, e5], dim=1))
        d5 = self.dec5(torch.cat([d4, e4], dim=1))
        d6 = self.dec6(torch.cat([d5, e3], dim=1))
        d7 = self.dec7(torch.cat([d6, e2], dim=1))
        out = self.final(torch.cat([d7, e1], dim=1))
        return out


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Discriminator (PatchGAN 70×70)
# ─────────────────────────────────────────────────────────────────────────────

class PatchGANDiscriminator(nn.Module):
    """
    70×70 PatchGAN discriminator.

    Conditions on (source, target) concatenated channel-wise.
    Outputs a spatial map of real/fake predictions – each cell covers a
    70×70 receptive field in the input.

    Input : (B, 6, 256, 256)   [source ∥ target/generated]
    Output: (B, 1, 30, 30)     logit map
    """

    def __init__(self, in_channels: int = 3, ndf: int = 64, norm: str = "batch"):
        super().__init__()
        self.model = nn.Sequential(
            # No norm on first layer
            ConvBlock(in_channels*2, ndf*1, norm="none",  activation="leaky"),
            ConvBlock(ndf*1,         ndf*2, norm=norm,     activation="leaky"),
            ConvBlock(ndf*2,         ndf*4, norm=norm,     activation="leaky"),
            ConvBlock(ndf*4,         ndf*8, stride=1, norm=norm, activation="leaky"),
            nn.Conv2d(ndf*8, 1, 4, 1, 1),   # final layer – no norm/activation
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = torch.cat([source, target], dim=1)
        return self.model(x)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Loss Functions
# ─────────────────────────────────────────────────────────────────────────────

class Pix2PixLoss:
    """
    Wraps the adversarial (BCE) and L1 reconstruction losses for pix2pix.

    Total generator loss:
        L_G = L_GAN(G) + λ * L_L1(G)
    """

    def __init__(self, lambda_l1: float = 100.0, device: str = "cpu"):
        self.lambda_l1 = lambda_l1
        self.device = device
        self.bce = nn.BCEWithLogitsLoss()
        self.l1  = nn.L1Loss()

    def discriminator_loss(
        self,
        real_pred: torch.Tensor,
        fake_pred: torch.Tensor,
    ) -> torch.Tensor:
        real_loss = self.bce(real_pred, torch.ones_like(real_pred))
        fake_loss = self.bce(fake_pred, torch.zeros_like(fake_pred))
        return (real_loss + fake_loss) * 0.5

    def generator_loss(
        self,
        fake_pred: torch.Tensor,
        generated: torch.Tensor,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        adv_loss = self.bce(fake_pred, torch.ones_like(fake_pred))
        l1_loss  = self.l1(generated, target) * self.lambda_l1
        total    = adv_loss + l1_loss
        return total, adv_loss, l1_loss


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Trainer
# ─────────────────────────────────────────────────────────────────────────────

class Pix2PixTrainer:
    """Manages the full training / evaluation loop for pix2pix."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and not cfg["cpu"] else "cpu"
        )
        print(f"[INFO] Using device: {self.device}")

        # ── Models ───────────────────────────────────────────────────────────
        self.G = UNetGenerator(
            in_channels=3, out_channels=3,
            ngf=cfg["ngf"], norm=cfg["norm"]
        ).to(self.device)

        self.D = PatchGANDiscriminator(
            in_channels=3, ndf=cfg["ndf"], norm=cfg["norm"]
        ).to(self.device)

        # ── Optimisers ───────────────────────────────────────────────────────
        self.opt_G = optim.Adam(self.G.parameters(),
                                lr=cfg["lr"], betas=(0.5, 0.999))
        self.opt_D = optim.Adam(self.D.parameters(),
                                lr=cfg["lr"], betas=(0.5, 0.999))

        # ── LR schedulers (linear decay after half the epochs) ────────────
        decay_start = cfg["epochs"] // 2
        decay_epochs = cfg["epochs"] - decay_start

        def lr_lambda(epoch):
            if epoch < decay_start:
                return 1.0
            return max(0.0, 1.0 - (epoch - decay_start) / decay_epochs)

        self.sched_G = optim.lr_scheduler.LambdaLR(self.opt_G, lr_lambda)
        self.sched_D = optim.lr_scheduler.LambdaLR(self.opt_D, lr_lambda)

        # ── Loss ─────────────────────────────────────────────────────────────
        self.criterion = Pix2PixLoss(
            lambda_l1=cfg["lambda_l1"], device=str(self.device)
        )

        # ── History ──────────────────────────────────────────────────────────
        self.history = {"epoch": [], "loss_G": [], "loss_D": [],
                        "loss_adv": [], "loss_l1": []}
        self.best_loss_G = float("inf")

        # ── Output dirs ──────────────────────────────────────────────────────
        self.out_dir       = Path(cfg["output_dir"])
        self.sample_dir    = self.out_dir / "samples"
        self.ckpt_dir      = self.out_dir / "checkpoints"
        self.plot_dir      = self.out_dir / "plots"
        for d in [self.sample_dir, self.ckpt_dir, self.plot_dir]:
            d.mkdir(parents=True, exist_ok=True)

    # ── Data loaders ─────────────────────────────────────────────────────────

    def _make_loader(self, split: str, augment: bool) -> DataLoader:
        dataset = PairedImageDataset(
            root_dir=str(Path(self.cfg["data_dir"]) / split),
            image_size=self.cfg["image_size"],
            augment=augment,
            direction=self.cfg["direction"],
        )
        return DataLoader(
            dataset,
            batch_size=self.cfg["batch_size"],
            shuffle=(split == "train"),
            num_workers=self.cfg["num_workers"],
            pin_memory=(str(self.device) == "cuda"),
        )

    # ── Single training step ──────────────────────────────────────────────────

    def _train_step(self, source, target):
        source = source.to(self.device)
        target = target.to(self.device)

        # ── Update D ────────────────────────────────────────────────────────
        self.opt_D.zero_grad()
        with torch.no_grad():
            fake = self.G(source)
        real_pred = self.D(source, target)
        fake_pred = self.D(source, fake.detach())
        loss_D = self.criterion.discriminator_loss(real_pred, fake_pred)
        loss_D.backward()
        self.opt_D.step()

        # ── Update G ────────────────────────────────────────────────────────
        self.opt_G.zero_grad()
        fake = self.G(source)
        fake_pred_for_G = self.D(source, fake)
        loss_G, loss_adv, loss_l1 = self.criterion.generator_loss(
            fake_pred_for_G, fake, target
        )
        loss_G.backward()
        self.opt_G.step()

        return (
            loss_D.item(), loss_G.item(),
            loss_adv.item(), loss_l1.item()
        )

    # ── Save / load checkpoints ──────────────────────────────────────────────

    def save_checkpoint(self, epoch: int, tag: str = "latest"):
        path = self.ckpt_dir / f"ckpt_{tag}.pth"
        torch.save({
            "epoch": epoch,
            "G_state": self.G.state_dict(),
            "D_state": self.D.state_dict(),
            "opt_G": self.opt_G.state_dict(),
            "opt_D": self.opt_D.state_dict(),
            "history": self.history,
            "cfg": self.cfg,
        }, path)
        print(f"  ✓ Checkpoint saved → {path}")

    def load_checkpoint(self, tag: str = "latest") -> int:
        path = self.ckpt_dir / f"ckpt_{tag}.pth"
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        ckpt = torch.load(path, map_location=self.device)
        self.G.load_state_dict(ckpt["G_state"])
        self.D.load_state_dict(ckpt["D_state"])
        self.opt_G.load_state_dict(ckpt["opt_G"])
        self.opt_D.load_state_dict(ckpt["opt_D"])
        self.history = ckpt.get("history", self.history)
        start_epoch = ckpt["epoch"] + 1
        print(f"[INFO] Resumed from epoch {ckpt['epoch']} (tag='{tag}')")
        return start_epoch

    # ── Visual samples ───────────────────────────────────────────────────────

    def save_samples(self, source, target, epoch: int, n: int = 4):
        """Save a grid of [source | generated | target] triplets."""
        # Clamp n to actual available images in the batch
        n = min(n, source.size(0))
        self.G.eval()
        with torch.no_grad():
            fake = self.G(source[:n].to(self.device))
        self.G.train()

        def denorm(t):
            return (t.cpu().clamp(-1, 1) + 1) / 2

        s = denorm(source[:n])
        f = denorm(fake)
        t = denorm(target[:n])

        # Each row: source | generated | target
        rows = []
        for i in range(n):
            rows.append(torch.cat([s[i], f[i], t[i]], dim=2))  # cat along W
        grid = torch.stack(rows, dim=0)                          # (n,3,H,3W)
        grid_img = vutils.make_grid(grid, nrow=1, padding=4, normalize=False)
        save_path = self.sample_dir / f"epoch_{epoch:04d}.png"
        vutils.save_image(grid_img, save_path)
        return save_path

    # ── Loss curves ──────────────────────────────────────────────────────────

    def plot_losses(self):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                                 facecolor="#1a1a2e")
        colors = {"loss_G": "#e94560", "loss_D": "#0f3460",
                  "loss_adv": "#e94560", "loss_l1": "#16213e"}

        for ax, (k1, k2, title) in zip(
            axes,
            [("loss_G", "loss_D", "Adversarial Losses"),
             ("loss_adv", "loss_l1", "Generator Breakdown")]
        ):
            ax.set_facecolor("#16213e")
            ax.plot(self.history["epoch"], self.history[k1],
                    label=k1, color="#e94560", linewidth=2)
            ax.plot(self.history["epoch"], self.history[k2],
                    label=k2, color="#0f9b8e", linewidth=2)
            ax.set_title(title, color="white", fontsize=13, fontweight="bold")
            ax.set_xlabel("Epoch", color="#aaa")
            ax.set_ylabel("Loss", color="#aaa")
            ax.tick_params(colors="#aaa")
            ax.spines[:].set_color("#333")
            ax.legend(facecolor="#0d0d1a", labelcolor="white")
            ax.grid(True, alpha=0.2)

        plt.tight_layout()
        save_path = self.plot_dir / "loss_curves.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor="#1a1a2e")
        plt.close()
        return save_path

    # ── Main train loop ──────────────────────────────────────────────────────

    def train(self, resume_tag: Optional[str] = None):
        start_epoch = 1
        if resume_tag:
            start_epoch = self.load_checkpoint(resume_tag)

        train_loader = self._make_loader("train", augment=True)
        try:
            val_loader = self._make_loader("val",   augment=False)
        except FileNotFoundError:
            val_loader = None
            print("[WARN] No 'val' split found – skipping validation samples.")

        fixed_batch = next(iter(val_loader or train_loader))
        fixed_src = fixed_batch["source"]
        fixed_tgt = fixed_batch["target"]

        print(f"\n{'='*60}")
        print(f"  pix2pix Training  |  {len(train_loader.dataset)} samples")
        print(f"  Epochs : {start_epoch} → {self.cfg['epochs']}")
        print(f"  Device : {self.device}")
        print(f"{'='*60}\n")

        for epoch in range(start_epoch, self.cfg["epochs"] + 1):
            t0 = time.time()
            ep_D, ep_G, ep_adv, ep_l1 = 0.0, 0.0, 0.0, 0.0

            self.G.train(); self.D.train()
            for batch in train_loader:
                d, g, adv, l1 = self._train_step(
                    batch["source"], batch["target"]
                )
                ep_D  += d; ep_G += g
                ep_adv += adv; ep_l1 += l1

            n = len(train_loader)
            ep_D /= n; ep_G /= n; ep_adv /= n; ep_l1 /= n

            self.sched_G.step(); self.sched_D.step()

            elapsed = time.time() - t0
            print(
                f"  Epoch [{epoch:4d}/{self.cfg['epochs']}]  "
                f"D={ep_D:.4f}  G={ep_G:.4f}  "
                f"adv={ep_adv:.4f}  L1={ep_l1:.4f}  "
                f"({elapsed:.1f}s)"
            )

            self.history["epoch"].append(epoch)
            self.history["loss_D"].append(ep_D)
            self.history["loss_G"].append(ep_G)
            self.history["loss_adv"].append(ep_adv)
            self.history["loss_l1"].append(ep_l1)

            # ── Periodic saves ───────────────────────────────────────────────
            if epoch % self.cfg["sample_interval"] == 0:
                sp = self.save_samples(fixed_src, fixed_tgt, epoch)
                print(f"  ↳ Sample saved → {sp}")

            self.save_checkpoint(epoch, tag="latest")

            if ep_G < self.best_loss_G:
                self.best_loss_G = ep_G
                self.save_checkpoint(epoch, tag="best")

            if epoch % 50 == 0:
                self.save_checkpoint(epoch, tag=f"ep{epoch}")

            if epoch % self.cfg["plot_interval"] == 0:
                self.plot_losses()

        # ── Final ────────────────────────────────────────────────────────────
        self.save_checkpoint(self.cfg["epochs"], tag="final")
        lp = self.plot_losses()
        print(f"\n  ✓ Training complete!  Loss plot → {lp}")

        # Save history JSON
        hist_path = self.out_dir / "history.json"
        with open(hist_path, "w") as f:
            json.dump(self.history, f, indent=2)
        print(f"  ✓ History → {hist_path}")

    # ── Inference ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def translate(self, source_image_path: str,
                  out_path: Optional[str] = None) -> str:
        """Translate a single source image and save the result."""
        self.G.eval()
        transforms = T.Compose([
            T.Resize((self.cfg["image_size"], self.cfg["image_size"]),
                     T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize([0.5]*3, [0.5]*3),
        ])
        img = Image.open(source_image_path).convert("RGB")
        tensor = transforms(img).unsqueeze(0).to(self.device)
        fake = self.G(tensor).squeeze(0).cpu()
        fake = (fake.clamp(-1, 1) + 1) / 2

        if out_path is None:
            stem = Path(source_image_path).stem
            out_path = str(self.out_dir / f"{stem}_translated.png")
        T.ToPILImage()(fake).save(out_path)
        print(f"  ✓ Translated image saved → {out_path}")
        return out_path

    # ── Test / evaluation loop ────────────────────────────────────────────────

    def evaluate(self, checkpoint_tag: str = "best"):
        """Run on the test set and save a comparison grid."""
        self.load_checkpoint(checkpoint_tag)
        try:
            test_loader = self._make_loader("test", augment=False)
        except FileNotFoundError:
            print("[ERROR] No 'test' split found.")
            return

        self.G.eval()
        test_dir = self.out_dir / "test_results"
        test_dir.mkdir(exist_ok=True)
        print(f"\n[INFO] Evaluating on {len(test_loader.dataset)} test images …")

        for i, batch in enumerate(test_loader):
            src = batch["source"].to(self.device)
            tgt = batch["target"].to(self.device)
            with torch.no_grad():
                fake = self.G(src)

            def denorm(t):
                return (t.clamp(-1, 1) + 1) / 2

            for j in range(src.size(0)):
                combined = torch.cat(
                    [denorm(src[j]), denorm(fake[j]), denorm(tgt[j])], dim=2
                )
                vutils.save_image(
                    combined,
                    test_dir / f"result_{i*self.cfg['batch_size']+j:05d}.png"
                )

        print(f"  ✓ Test results saved → {test_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Dataset Downloader Helper
# ─────────────────────────────────────────────────────────────────────────────

def download_dataset(name: str, data_root: str = "data"):
    """
    Downloads an official pix2pix dataset from the Berkeley server.

    Supported: facades, cityscapes, maps, edges2shoes, edges2handbags,
               night2day, apple2orange, horse2zebra, summer2winter_yosemite
    """
    import urllib.request
    import zipfile

    base_url = "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/"
    datasets = {
        "facades":           "facades.tar.gz",
        "cityscapes":        "cityscapes.tar.gz",
        "maps":              "maps.tar.gz",
        "edges2shoes":       "edges2shoes.tar.gz",
        "edges2handbags":    "edges2handbags.tar.gz",
        "night2day":         "night2day.tar.gz",
    }

    if name not in datasets:
        print(f"[ERROR] Unknown dataset '{name}'. Available: {list(datasets)}")
        return

    save_path = Path(data_root) / datasets[name]
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not save_path.exists():
        url = base_url + datasets[name]
        print(f"[INFO] Downloading {name} from {url} …")
        urllib.request.urlretrieve(url, save_path)
        print(f"  ✓ Downloaded → {save_path}")

    print(f"[INFO] Extracting {save_path} …")
    import tarfile
    with tarfile.open(save_path, "r:gz") as tar:
        tar.extractall(data_root)
    print(f"  ✓ Extracted → {data_root}/{name}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="pix2pix cGAN – Image-to-Image Translation"
    )
    p.add_argument("--mode", choices=["train", "test", "demo", "download"],
                   default="train")

    # Dataset
    p.add_argument("--dataset",    default="facades",
                   help="Dataset name for --mode download")
    p.add_argument("--data_dir",   default="data/facades",
                   help="Root dir with train/ val/ test/ splits")
    p.add_argument("--direction",  default="AtoB",
                   choices=["AtoB", "BtoA"])
    p.add_argument("--image_size", type=int, default=256)

    # Model
    p.add_argument("--ngf",  type=int, default=64,
                   help="# generator base filters")
    p.add_argument("--ndf",  type=int, default=64,
                   help="# discriminator base filters")
    p.add_argument("--norm", default="batch",
                   choices=["batch", "instance"])

    # Training
    p.add_argument("--epochs",     type=int,   default=200)
    p.add_argument("--batch_size", type=int,   default=1)
    p.add_argument("--lr",         type=float, default=2e-4)
    p.add_argument("--lambda_l1",  type=float, default=100.0)
    p.add_argument("--cpu",        action="store_true",
                   help="Force CPU even if CUDA is available")
    p.add_argument("--num_workers",type=int,   default=4)

    # Checkpointing / output
    p.add_argument("--output_dir",       default="output_pix2pix")
    p.add_argument("--checkpoint",       default=None,
                   help="Checkpoint tag to load (e.g. 'best', 'latest')")
    p.add_argument("--resume",           default=None,
                   help="Resume training from this checkpoint tag")
    p.add_argument("--sample_interval",  type=int, default=5)
    p.add_argument("--plot_interval",    type=int, default=10)

    # Demo
    p.add_argument("--input_image", default=None,
                   help="Path to source image for --mode demo")
    p.add_argument("--output_image", default=None,
                   help="Where to save the translated image in demo mode")

    return p.parse_args()


def main():
    args = parse_args()
    cfg  = vars(args)

    if args.mode == "download":
        download_dataset(args.dataset)
        return

    trainer = Pix2PixTrainer(cfg)

    if args.mode == "train":
        trainer.train(resume_tag=args.resume)

    elif args.mode == "test":
        tag = args.checkpoint or "best"
        trainer.evaluate(checkpoint_tag=tag)

    elif args.mode == "demo":
        if not args.input_image:
            print("[ERROR] --input_image is required for demo mode.")
            sys.exit(1)
        tag = args.checkpoint or "best"
        trainer.load_checkpoint(tag)
        trainer.translate(args.input_image, args.output_image)


if __name__ == "__main__":
    main()
