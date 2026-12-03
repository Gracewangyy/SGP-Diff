"""Segmentation and one-step diffusion objectives."""

import torch
import torch.nn.functional as F

from segmentation_metrics import mask_probability, soft_dice_loss


def dice_ce_loss(logits, target, eps=1.0e-6):
    target_long = target[:, 0].long() if target.ndim == 4 else target.long()
    cross_entropy = F.cross_entropy(logits.float(), target_long)
    probability = mask_probability(logits)
    target_float = target.float()
    dimensions = tuple(range(1, probability.ndim))
    intersection = (probability * target_float).sum(dim=dimensions)
    denominator = probability.sum(dim=dimensions) + target_float.sum(
        dim=dimensions
    )
    dice = 1.0 - (
        (2.0 * intersection + float(eps)) / (denominator + float(eps))
    ).mean()
    return cross_entropy + dice


def one_step_losses(
    output,
    target,
    target_latent,
    scheduler,
    dice_weight=1.0,
    ce_weight=0.05,
    epsilon_weight=0.1,
    segmentation_target=None,
):
    """Direct full-mask one-step loss with a true epsilon target.

    The target is the complete GT mask latent. No segmentation residual is
    constructed; epsilon_target is only the analytic diffusion target that
    maps the noisy proposal state to the GT latent at t_diff.
    """
    logits = output["mask_logit"]
    segmentation_target = target if segmentation_target is None else segmentation_target
    segmentation_logits = logits
    if segmentation_logits.shape[-2:] != segmentation_target.shape[-2:]:
        segmentation_logits = F.interpolate(
            segmentation_logits,
            size=segmentation_target.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    target_long = (
        segmentation_target[:, 0].long()
        if segmentation_target.ndim == 4
        else segmentation_target.long()
    )
    dice = soft_dice_loss(segmentation_logits, segmentation_target)
    cross_entropy = F.cross_entropy(segmentation_logits.float(), target_long)
    alpha_diff = scheduler._extract(
        scheduler.alphas_cumprod, output["t_diff"], target_latent
    )
    epsilon_target = (
        output["noisy_proposal"].float()
        - alpha_diff.float().sqrt() * target_latent.float()
    ) / (1.0 - alpha_diff.float()).clamp_min(1.0e-6).sqrt()
    epsilon_mse = F.mse_loss(
        output["epsilon_prediction"].float(), epsilon_target
    )
    segmentation = dice_weight * dice + ce_weight * cross_entropy
    total = segmentation + epsilon_weight * epsilon_mse
    return {
        "loss": total,
        "dice_loss": dice,
        "ce_loss": cross_entropy,
        "epsilon_mse": epsilon_mse,
        "segmentation": segmentation,
        "final_probability": mask_probability(logits),
        "segmentation_probability": mask_probability(segmentation_logits),
        "epsilon_target": epsilon_target,
    }


def direct_refinement_losses(
    output,
    target,
    dice_weight=1.0,
    ce_weight=0.05,
    segmentation_target=None,
):
    """Dice+CE objective for the deterministic DiT ablation."""
    logits = output["mask_logit"]
    segmentation_target = target if segmentation_target is None else segmentation_target
    segmentation_logits = logits
    if segmentation_logits.shape[-2:] != segmentation_target.shape[-2:]:
        segmentation_logits = F.interpolate(
            segmentation_logits,
            size=segmentation_target.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    target_long = (
        segmentation_target[:, 0].long()
        if segmentation_target.ndim == 4
        else segmentation_target.long()
    )
    dice = soft_dice_loss(segmentation_logits, segmentation_target)
    cross_entropy = F.cross_entropy(segmentation_logits.float(), target_long)
    segmentation = float(dice_weight) * dice + float(ce_weight) * cross_entropy
    return {
        "loss": segmentation,
        "dice_loss": dice,
        "ce_loss": cross_entropy,
        "epsilon_mse": segmentation.new_zeros(()),
        "segmentation": segmentation,
        "final_probability": mask_probability(logits),
        "segmentation_probability": mask_probability(segmentation_logits),
    }


def stage1_losses(output, target):
    segmentation = dice_ce_loss(output["mask_logit"], target)
    proposal_mu = output["proposal_mu"].float()
    proposal_logvar = output["proposal_logvar"].float()
    proposal_kl = -0.5 * (
        1.0 + proposal_logvar - proposal_mu.square() - proposal_logvar.exp()
    ).mean()
    return {
        "dice_ce": segmentation,
        "kl": proposal_kl,
        "final_probability": mask_probability(output["mask_logit"]),
    }
