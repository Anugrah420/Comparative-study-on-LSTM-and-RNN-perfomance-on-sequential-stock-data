import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from typing import Tuple

from core import config


def select_device(requested: str = "auto") -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but PyTorch cannot see a CUDA GPU.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    epochs: int = config.EPOCHS,
    patience: int = config.PATIENCE,
) -> Tuple[nn.Module, int]:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    huber = nn.HuberLoss(delta=config.HUBER_DELTA)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).float()),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
    )
    xv = torch.from_numpy(X_val).float().to(device)
    yv = torch.from_numpy(y_val).float().to(device)

    best_loss = float("inf")
    best_epoch = 1
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            exp_pred, ret_pred = model(xb)
            loss = (
                huber(ret_pred, yb)
                + config.UTILITY_WEIGHT * (-(exp_pred * yb).mean() + config.EXPOSURE_COST_PENALTY * (exp_pred ** 2).mean())
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            ev, rv = model(xv)
            val_loss = (
                huber(rv, yv)
                + config.UTILITY_WEIGHT * (-(ev * yv).mean() + config.EXPOSURE_COST_PENALTY * (ev ** 2).mean())
            ).item()

        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    return model, best_epoch
