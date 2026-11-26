import numpy as np
import torch

from src.models import PalmEmbedder
from conftest import seed_all


def test_model_initialisation_is_deterministic_for_fixed_seed():
    seed_all(123)
    first = PalmEmbedder(embedding_dim=16, pretrained=False)
    first_weight = first.embedding.weight.detach().clone()
    seed_all(123)
    second = PalmEmbedder(embedding_dim=16, pretrained=False)
    assert torch.equal(first_weight, second.embedding.weight.detach())
    output = second(torch.zeros(2, 3, 32, 32))
    assert np.allclose(torch.linalg.vector_norm(output, dim=1).detach().numpy(), 1.0)
