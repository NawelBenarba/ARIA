"""
ARIA Defense — None (no_defense: Standard Cross-Entropy)
=======================================================
No defense applied during fine-tuning.
Standard cross-entropy training — the no_defense for comparison.

This module follows the same interface as all other defense methods,
so the pipeline can call it uniformly regardless of which defense is selected.
"""

import torch
import torch.nn as nn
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
    Standard cross-entropy training — no defense.

    Args:
        model       : Model being fine-tuned.
        train_loader: DataLoader for training data.
        optimizer   : Optimizer (e.g. SGD or Adam).
        criterion   : Loss function (CrossEntropyLoss for multiclass).
        device      : Torch device string.
        epoch       : Current epoch index (unused here, kept for interface consistency).
        cfg         : Defense config (unused for none, kept for interface consistency).

    Returns:
        (accuracy, avg_loss) for this epoch.
    """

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
            
            loss = criterion(outputs_loss, targets_loss)
            loss.backward()
            optimizer.step()

            if isinstance(criterion, nn.BCEWithLogitsLoss):
                preds = (outputs_loss > 0).long()
            else:
                preds = (outputs_loss > 0.5).long()
            correct += (preds == targets_loss.long()).sum().item()
        else:
            targets_loss = targets.long()
            loss = criterion(outputs, targets_loss)
            loss.backward()
            optimizer.step()

            correct += outputs.argmax(dim=1).eq(targets_loss.view(-1)).sum().item()

        total_loss += loss.item() * inputs.size(0)
        total += inputs.size(0)

    return (correct / total), (total_loss / total)
