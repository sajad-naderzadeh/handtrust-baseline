import numpy as np
import torch

from src.datasets import PKBatchSampler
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


def test_pk_sampler_has_multiple_positive_examples_and_is_deterministic():
    labels = [identity for identity in range(4) for _ in range(3)]
    sampler = PKBatchSampler(labels, identities_per_batch=3, samples_per_identity=2, seed=9)
    first = list(sampler)
    sampler.set_epoch(0)
    second = list(sampler)
    assert first == second
    for batch in first:
        counts = {label: sum(labels[index] == label for index in batch) for label in set(labels[index] for index in batch)}
        assert sorted(counts.values()) == [2, 2, 2]
