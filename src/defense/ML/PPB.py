"""
ARIA Defense — PPB (Pair-based Posterior Balancing)
===================================================
Yuan & Zhang, "Membership Inference Attacks and Defenses in Neural Network
Pruning", USENIX Security 2022 (Eq. 5-6).
Authors' code: https://github.com/Machine-Learning-Security-Lab/mia_prune
(BaseModel.train_defend_ppb in base_model.py).

Adds a KL term to the training loss during fine-tuning, so that the ranked
posteriors of paired samples become similar. This reduces the confidence gap
between members and non-members:

    loss = prediction_loss + lambda * KL(R(f(x_k)) || R(f(x_j)))

R sorts a posterior in decreasing order. Each mini-batch of size B gives B // 2
pairs. As in the authors' code, the prediction loss and the KL term are both
averaged over the batch, and pairs are random because the train loader shuffles.

The authors' code only covers multiclass models. Single-logit binary models are
an ARIA extension: the logit z is treated as the two-class logits [z, 0].

This module follows the same interface as all other defense methods,
so the pipeline can call it uniformly regardless of which defense is selected.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def fit_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    epoch: int,
    cfg,
) -> tuple[float, float]:
    """
    One training epoch with the PPB loss (prediction loss + lambda * KL).

    Args:
        model       : Model being fine-tuned.
        train_loader: DataLoader for training data.
        optimizer   : Optimizer (e.g. SGD or Adam).
        criterion   : Prediction loss on logits: CrossEntropyLoss (multiclass) or
                      BCEWithLogitsLoss (binary). BCELoss is rejected.
        device      : Torch device string.
        epoch       : Current epoch index (unused here, kept for interface consistency).
        cfg         : Defense config. cfg.defend_arg is lambda, the weight of the KL term.

    Returns:
        (accuracy, avg_loss) for this epoch. avg_loss includes lambda * KL.
    """
    if isinstance(criterion, nn.BCELoss):
        raise ValueError(
            "PPB needs logits, but BCELoss takes probabilities. Use BCEWithLogitsLoss."
        )

    total_loss = 0.0
    correct = 0
    total = 0

    for batch in train_loader:
        inputs, targets = batch[0].to(device), batch[1].to(device)

        optimizer.zero_grad()
        outputs = model(inputs)

        if isinstance(criterion, (nn.BCELoss, nn.BCEWithLogitsLoss)):
            targets_loss = targets.float()
            if outputs.ndim > 1 and outputs.shape[-1] == 1:
                outputs_loss = outputs.squeeze(-1)
            else:
                outputs_loss = outputs
            if targets_loss.ndim > 1 and targets_loss.shape[-1] == 1:
                targets_loss = targets_loss.squeeze(-1)
            
            loss = ppb_custom_loss(outputs_loss, targets_loss, criterion, cfg.defend_arg)
            loss.backward()
            optimizer.step()

            if isinstance(criterion, nn.BCEWithLogitsLoss):
                preds = (outputs_loss > 0).long()
            else:
                preds = (outputs_loss > 0.5).long()
            correct += (preds == targets_loss.long()).sum().item()
        else:
            targets_loss = targets.long()
            loss = ppb_custom_loss(outputs, targets_loss, criterion, cfg.defend_arg)
            loss.backward()
            optimizer.step()

            correct += outputs.argmax(dim=1).eq(targets_loss.view(-1)).sum().item()

        total_loss += loss.item() * inputs.size(0)
        total += inputs.size(0)

    return (correct / total), (total_loss / total)

def ppb_custom_loss(outputs, targets, criterion, defend_arg):
    """Return the prediction loss + defend_arg (lambda) * the PPB KL term."""
    loss = criterion(outputs, targets)
    loss_ppb = _ppb_kl(outputs)
    new_loss = loss + defend_arg * loss_ppb
    return new_loss

def _ppb_kl(outputs: torch.Tensor) -> torch.Tensor:
    """
    KL between the ranked posteriors of the pairs formed by the two halves of the batch.

    Args:
        outputs: Logits, of shape [B, num_classes], or [B] for a single-logit binary model.

    Sorting the logits before the softmax gives the sorted posteriors, since the softmax
    preserves the order. With an odd batch size the last sample is left out of the pairs;
    with a batch of one sample the KL is 0.

    """
    if outputs.ndim == 1:  # single-logit binary: softmax([z, 0]) == [sigmoid(z), 1 - sigmoid(z)]
        outputs = torch.stack([outputs, torch.zeros_like(outputs)], dim=-1)

    num_cls = outputs.size(-1)
    ranked_outputs, _ = torch.topk(outputs, num_cls, dim=-1)

    size = outputs.size(0)
    even_size = size // 2 * 2
    if even_size > 0:
        return F.kl_div(
            F.log_softmax(ranked_outputs[: even_size // 2], dim=-1),
            F.log_softmax(ranked_outputs[even_size // 2 : even_size], dim=-1),
            reduction="batchmean",
            log_target=True,
        )
    return torch.zeros((), device=outputs.device)