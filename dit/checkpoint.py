from pathlib import Path

import torch

from .correction import SGPDiffCorrectionDiT
from .scheduler import DiffusionScheduler


# Kept for checkpoint compatibility with trained weights.
STAGE_NAME = "v5_naosd_separate_proposal_encoder_epsilon_250_100"


def save_checkpoint(path, model, scheduler, step, training_config=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "stage": STAGE_NAME,
            "step": int(step),
            "model_config": model.config_dict(),
            "model_state": model.state_dict(),
            "scheduler_config": scheduler.config_dict(),
            "training_config": dict(training_config or {}),
        },
        path,
    )


def load_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("stage") != STAGE_NAME:
        raise ValueError(f"Expected a {STAGE_NAME!r} checkpoint")
    model = SGPDiffCorrectionDiT(**payload["model_config"]).to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    scheduler = DiffusionScheduler(**payload["scheduler_config"]).to(device)
    return model, scheduler, payload
