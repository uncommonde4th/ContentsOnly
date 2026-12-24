"""Frozen ten-layer encoder and paper decoder. Imported only on demand."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .offline import load_yolo

from contentsonly.detectors.outlines import paper_detection


def block(n, k):
    return nn.Sequential(nn.Conv2d(n, k, 1, bias=False), nn.GroupNorm(4, k), nn.SiLU(),
                         nn.Conv2d(k, k, 3, padding=1, bias=False), nn.GroupNorm(4, k), nn.SiLU())


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = block(256, 32)
        self.up = nn.ModuleList([block(160, 32), block(96, 24), block(56, 16), block(32, 8)])
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, features):
        x = self.start(features[-1])
        for layer, skip in zip(self.up, reversed(features[:-1])):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = layer(torch.cat((x, skip), 1))
        return F.interpolate(self.head(x), scale_factor=2, mode="bilinear", align_corners=False)


class PaperDetector:
    def __init__(self, files, device):
        self.device = device
        net = load_yolo(str(files["encoder"])).model.model[:10]
        self.encoder = net.requires_grad_(False).eval().to(device)
        decoder = Decoder()
        decoder.load_state_dict(torch.load(files["decoder"], map_location="cpu", weights_only=True))
        self.decoder = decoder.eval().to(device)

    @torch.inference_mode()
    def detect(self, image):
        h, w = image.shape[:2]
        n = 384
        width, height = max(1, round(w * n / max(w, h))), max(1, round(h * n / max(w, h)))
        x, y = (n - width) // 2, (n - height) // 2
        data = np.full((n, n, 3), 114, np.uint8)
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        data[y:y+height, x:x+width] = resized[:, :, ::-1]
        tensor = torch.from_numpy(data[None]).permute(0, 3, 1, 2).to(self.device).float() / 255
        features = []
        for i, layer in enumerate(self.encoder):
            tensor = layer(tensor)
            if i in (0, 2, 4, 6, 9):
                features.append(tensor)
        prob = self.decoder(features).sigmoid()[0, 0].cpu().numpy()
        roi = prob[y:y+height, x:x+width]
        mask = np.uint8(cv2.resize(roi, (w, h)) >= .5) * 255
        foreground = roi[roi >= .5]
        score = float(foreground.mean()) if foreground.size else None
        return paper_detection(mask, score)
