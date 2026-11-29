"""Explicit answer-only auxiliary NLL; separate from GRPO rewards."""
import math

import torch


def correction_loss(logp, answer_mask, weights, world_size=1, eta=.02, source_windows=8):
    assert type(world_size) is int and world_size > 0
    assert source_windows == 8
    assert isinstance(eta, (float, int)) and math.isfinite(eta) and eta >= 0
    assert logp.shape == answer_mask.shape and logp.ndim == 2
    assert bool(((answer_mask == 0) | (answer_mask == 1)).all())
    count = answer_mask.sum(-1)
    assert bool((count > 0).all())
    assert weights.shape == count.shape and bool(torch.isfinite(weights).all())
    assert bool(((weights >= 0) & (weights <= 1)).all())
    nll = -(logp * answer_mask.detach()).sum(-1) / count.detach()
    loss = eta * (nll * weights.detach()).sum() * world_size / source_windows
    return loss, nll
