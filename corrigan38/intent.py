"""Optional supervision from command labels. The classifier stays out of the speech export."""

import torch
import torch.nn.functional as F

from . import listen_train, speech


def loss(encoded: torch.Tensor, spans: torch.Tensor, labels: torch.Tensor, head) -> torch.Tensor:
    # Padding after a command varies with the other members of its batch.
    limit = encoded.shape[1]
    start = spans[:, 0] // speech.STACK
    end = ((spans[:, 1] + speech.TAIL) // speech.STACK).clamp(max=limit)
    positions = torch.arange(limit, device=encoded.device)[None, :]
    valid = (positions >= start[:, None]) & (positions < end[:, None])
    pooled = (encoded * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
    # An all-unlabelled batch contributes zero, even when grouped by length.
    return F.cross_entropy(head(pooled), labels, ignore_index=-1, reduction="sum") / len(labels)


def joint(weights, config, batch, labels, head, strength: float) -> torch.Tensor:
    frames, targets, lengths, spans = batch
    bounds = spans.to(frames.device)
    encoded = listen_train.encode(weights, config, frames, bounds)
    logits = listen_train.project_phones(weights, encoded)
    ctc = listen_train.alignment_loss(logits, targets, lengths, spans, speech.TAIL)
    if not strength:
        return ctc
    return ctc + strength * loss(encoded, bounds, labels.to(frames.device), head)
