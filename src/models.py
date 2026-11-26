"""ResNet-18 embedding model and ArcFace classification head."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights


class PalmEmbedder(nn.Module):
    def __init__(self, embedding_dim=128, pretrained=True):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone = nn.Sequential(*list(net.children())[:-1])
        self.embedding = nn.Linear(512, embedding_dim)
    def forward(self, x):
        return F.normalize(self.embedding(self.backbone(x).flatten(1)), dim=1)


class ArcFaceHead(nn.Module):
    def __init__(self, embedding_dim, num_classes, margin=0.5, scale=30.0):
        super().__init__(); self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight); self.margin, self.scale = margin, scale
    def forward(self, embeddings, labels=None):
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight)).clamp(-1+1e-7, 1-1e-7)
        if labels is not None:
            theta = torch.acos(cosine); target = torch.cos(theta + self.margin)
            cosine = cosine.scatter(1, labels[:, None], target.gather(1, labels[:, None]))
        return cosine * self.scale


def batch_hard_triplet(embeddings, labels, margin=0.2):
    distances = 1 - embeddings @ embeddings.T
    same = labels[:, None].eq(labels[None, :]); same.fill_diagonal_(False)
    positive = distances.masked_fill(~same, -float("inf")).max(1).values
    negative = distances.masked_fill(same | torch.eye(len(labels), device=labels.device, dtype=torch.bool), float("inf")).min(1).values
    valid = torch.isfinite(positive) & torch.isfinite(negative)
    if not valid.any(): return embeddings.sum() * 0
    return torch.relu(positive[valid] - negative[valid] + margin).mean()
