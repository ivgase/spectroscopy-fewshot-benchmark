import random

import torch
from scipy.signal import savgol_filter
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from models.snail_resnet import ResNet1D, ResidualBlock1D


class SpectralSimCLR(nn.Module):
    def __init__(self, projection_dim=256):
        super().__init__()
        self.backbone = ResNet1D(ResidualBlock1D, [2, 2, 2, 2], initialize_weights=False)
        # Keep the original checkpoint keys, including backbone.fc.{0,2}.
        self.backbone.fc = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, projection_dim))

    def encode(self, spectra):
        return self.backbone(spectra)

    def forward(self, spectra):
        return self.backbone.fc(self.encode(spectra))


def augment_spectrum(spectrum):
    if random.random() < 0.5:
        spectrum = spectrum + 0.01 * torch.randn_like(spectrum)
    if random.random() < 0.4:
        spectrum = spectrum * random.uniform(0.9, 1.1)
    if random.random() < 0.3:
        spectrum = spectrum + random.uniform(-0.05, 0.05)
    if random.random() < 0.3 and spectrum.numel() >= 5:
        max_window = min(15, spectrum.numel())
        max_window -= (max_window + 1) % 2
        window = random.randint(5, max_window)
        window = min(window + (window + 1) % 2, max_window)
        order = random.randint(2, min(4, window - 1))
        spectrum = torch.from_numpy(savgol_filter(spectrum.numpy(), window, order))
    return spectrum


def contrastive_views(spectra):
    first_views = [augment_spectrum(spectrum) for spectrum in spectra]
    second_views = [augment_spectrum(spectrum) for spectrum in spectra]
    return pad_sequence(first_views + second_views, batch_first=True).unsqueeze(1)


def contrastive_loss(projected, temperature):
    features = F.normalize(projected.float(), dim=1)
    logits = features @ features.T / temperature
    diagonal = torch.eye(len(logits), dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(diagonal, float("-inf"))
    positives = (torch.arange(len(logits), device=logits.device) + len(logits) // 2) % len(logits)
    return F.cross_entropy(logits, positives)


def prototype_predictions(query, support, labels, temperature=0.4):
    distances = torch.cdist(query, support, compute_mode="donot_use_mm_for_euclid_dist")
    return (-distances / temperature).softmax(dim=1) @ labels
