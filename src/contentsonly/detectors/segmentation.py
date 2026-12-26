"""Frozen ten-layer encoder and paper decoder. Imported only on demand."""
import torch
from torch import nn
from torch.nn import functional as F
from .offline import load_yolo

from .paper import prepare, finish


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


class PaperNetwork(nn.Module):
    """Frozen encoder and decoder with one probability output."""

    def __init__(self, files, device):
        super().__init__()
        net = load_yolo(str(files["encoder"])).model.model[:10]
        self.encoder = net.requires_grad_(False).eval().to(device)
        decoder = Decoder()
        decoder.load_state_dict(torch.load(files["decoder"], map_location="cpu", weights_only=True))
        self.decoder = decoder.eval().to(device)

    def forward(self, tensor):
        features = []
        for i, layer in enumerate(self.encoder):
            tensor = layer(tensor)
            if i in (0, 2, 4, 6, 9):
                features.append(tensor)
        return self.decoder(features).sigmoid()


class PaperDetector:
    def __init__(self, files, device):
        self.device = device
        self.network = PaperNetwork(files, device).eval()

    @torch.inference_mode()
    def detect(self, image):
        data, geometry = prepare(image)
        tensor = torch.from_numpy(data).to(self.device)
        return finish(self.network(tensor)[0, 0].cpu().numpy(), geometry)
