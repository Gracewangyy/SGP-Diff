"""Binary segmentation and topology metrics used by the archived runs."""

import numpy as np
import torch
from skimage.measure import euler_number, label as skimage_label
from skimage.morphology import skeletonize


def mask_probability(logits):
    if logits.ndim != 4 or logits.shape[1] != 2:
        raise ValueError(f"Expected [B,2,H,W] logits, got {tuple(logits.shape)}")
    return torch.softmax(logits.float(), dim=1)[:, 1:2]


def soft_dice_loss(logits, target, eps=1.0e-6):
    probability = mask_probability(logits)
    target = target.float()
    dimensions = tuple(range(1, probability.ndim))
    intersection = (probability * target).sum(dim=dimensions)
    denominator = probability.sum(dim=dimensions) + target.sum(dim=dimensions)
    return 1.0 - ((2.0 * intersection + eps) / (denominator + eps)).mean()


def hard_dice(probability, target, threshold=0.5):
    prediction = probability >= float(threshold)
    truth = target > 0.5
    intersection = (prediction & truth).flatten(1).sum(1).float()
    denominator = prediction.flatten(1).sum(1) + truth.flatten(1).sum(1)
    return (2.0 * intersection + 1.0e-6) / (denominator.float() + 1.0e-6)


def binary_metrics(prediction, target):
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    true_positive = np.logical_and(prediction, target).sum()
    false_positive = np.logical_and(prediction, ~target).sum()
    false_negative = np.logical_and(~prediction, target).sum()
    denominator = prediction.sum() + target.sum()
    dice = 2.0 * true_positive / denominator if denominator else 1.0
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 1.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 1.0
    union = true_positive + false_positive + false_negative
    jaccard = true_positive / union if union else 1.0
    return float(dice), float(precision), float(recall), float(jaccard)


def skeleton_dice(prediction, target):
    """Archived MitoEM clDice with exact overlap counts."""
    prediction_skeleton = skeletonize(prediction)
    target_skeleton = skeletonize(target)
    precision = (prediction_skeleton & target).sum() / max(int(prediction_skeleton.sum()), 1)
    recall = (target_skeleton & prediction).sum() / max(int(target_skeleton.sum()), 1)
    return float(2 * precision * recall / max(precision + recall, 1e-30))


def betti_numbers(mask):
    """Return Betti-0 and Betti-1 using the project topology convention.

    The convention is an 8-connected foreground (``connectivity=2``); the
    Euler characteristic then uses the dual 4-connected background.  For a
    planar binary mask, beta-1 is the number of holes.
    """
    mask = np.asarray(mask, dtype=bool)
    components = int(skimage_label(mask, connectivity=2, return_num=True)[1])
    beta1 = int(components - euler_number(mask, connectivity=2))
    return components, beta1


def topology_metrics(prediction, target):
    """Compute clDice and global/local topology metrics for one binary mask.

    This follows the topology evaluator used elsewhere in the project: clDice
    is skeleton precision/recall, and local Betti errors are averaged over
    non-overlapping 64x64 patches (the 400x400 edge remainder is excluded).
    """
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if prediction.any() and target.any():
        prediction_skeleton = skeletonize(prediction)
        target_skeleton = skeletonize(target)
        topology_precision = np.logical_and(
            prediction_skeleton, target
        ).sum() / (prediction_skeleton.sum() + 1e-6)
        topology_sensitivity = np.logical_and(
            target_skeleton, prediction
        ).sum() / (target_skeleton.sum() + 1e-6)
        cldice = (
            2.0 * topology_precision * topology_sensitivity + 1e-6
        ) / (topology_precision + topology_sensitivity + 1e-6)
    else:
        topology_precision = topology_sensitivity = cldice = float(
            not prediction.any() and not target.any()
        )
    prediction_betti = betti_numbers(prediction)
    target_betti = betti_numbers(target)
    local_errors = []
    for y in range(0, prediction.shape[0] - 63, 64):
        for x in range(0, prediction.shape[1] - 63, 64):
            patch = np.s_[y : y + 64, x : x + 64]
            local_errors.append(
                np.abs(
                    np.asarray(betti_numbers(prediction[patch]))
                    - np.asarray(betti_numbers(target[patch]))
                )
            )
    if local_errors:
        local_error = np.mean(local_errors, axis=0)
    else:
        local_error = np.zeros(2, dtype=np.float32)
    return {
        "cldice": float(cldice),
        "topology_precision": float(topology_precision),
        "topology_sensitivity": float(topology_sensitivity),
        "betti0": int(prediction_betti[0]),
        "betti1": int(prediction_betti[1]),
        "betti0_error": int(abs(prediction_betti[0] - target_betti[0])),
        "betti1_error": int(abs(prediction_betti[1] - target_betti[1])),
        "local64_betti0_error": float(local_error[0]),
        "local64_betti1_error": float(local_error[1]),
    }
