"""關鍵點模型：載入 best.pt，輸入一張超音波圖，輸出 4 個點（原圖座標）與信心度。
前處理與訓練時完全相同：灰階 → 右下補黑邊成正方形 → 縮成 256×256 → 正規化 → 複製成 3 通道。
"""
from dataclasses import dataclass

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

from . import config


@dataclass
class Prediction:
    points: np.ndarray        # (4, 2) 原圖座標 (x, y)
    points_256: np.ndarray    # (4, 2) 256×256 座標
    confidence: np.ndarray    # (4,) 每個點的峰值機率（0–1，越高越有把握）
    scale: float              # 原圖 → 256 的縮放倍率


def decode(prob: torch.Tensor, win: int = 2) -> torch.Tensor:
    """prob: (B,K,H,W) 機率圖 → (B,K,2) 次像素座標（與訓練筆記本相同）"""
    B, K, H, W = prob.shape
    idx = prob.flatten(2).argmax(-1)
    cy, cx = (idx // W).float(), (idx % W).float()
    ys = torch.arange(H, device=prob.device).float()
    xs = torch.arange(W, device=prob.device).float()
    my = ((ys.view(1, 1, H) - cy[..., None]).abs() <= win).float()
    mx = ((xs.view(1, 1, W) - cx[..., None]).abs() <= win).float()
    w = prob.clamp(min=0) * my[..., :, None] * mx[..., None, :]
    s = w.sum((-1, -2)).clamp(min=1e-12)
    return torch.stack([(w.sum(-2) * xs).sum(-1) / s, (w.sum(-1) * ys).sum(-1) / s], -1)


class KeypointModel:
    def __init__(self, path=config.MODEL_PATH, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = smp.Unet("resnet18", encoder_weights=None, in_channels=3, classes=4)
        self.loaded = False
        self.info = {}
        if path and path.exists():
            ck = torch.load(path, map_location=self.device, weights_only=False)
            self.net.load_state_dict(ck["model"] if "model" in ck else ck)
            self.info = {"epoch": ck.get("epoch"), "val_mae_mm": ck.get("val")}
            self.loaded = True
        self.net.to(self.device).eval()

    @staticmethod
    def preprocess(img: np.ndarray):
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = img.shape
        side = max(h, w)
        scale = config.IMG_SIZE / side
        sq = cv2.copyMakeBorder(img, 0, side - h, 0, side - w, cv2.BORDER_CONSTANT, value=0)
        small = cv2.resize(sq, (config.IMG_SIZE, config.IMG_SIZE), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(small.astype(np.float32) / 255.0)
        x = ((x - 0.45) / 0.225)[None].repeat(3, 1, 1)
        return x, scale

    @torch.no_grad()
    def predict(self, img: np.ndarray) -> Prediction:
        x, scale = self.preprocess(img)
        logits = self.net(x[None].to(self.device)).float()
        B, K, H, W = logits.shape
        prob = logits.flatten(2).softmax(-1).view(B, K, H, W)
        pts256 = decode(prob)[0].cpu().numpy()
        conf = prob.flatten(2).max(-1).values[0].cpu().numpy()
        return Prediction(points=pts256 / scale, points_256=pts256, confidence=conf, scale=scale)
