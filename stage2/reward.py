"""Hard-mask rewards with the original variance and boundary regions."""

import torch
import torch.nn.functional as F


EPSILON = 1e-6


def dilate(mask, radius):
    if radius <= 0:
        return mask.float()
    kernel = 2 * radius + 1
    return F.max_pool2d(mask.float(), kernel, stride=1, padding=radius)


def boundary(mask):
    mask = mask.float()
    eroded = 1.0 - F.max_pool2d(1.0 - mask, 3, stride=1, padding=1)
    return mask - eroded


def uncertainty_region(probabilities, target, settings, threshold):
    variance = probabilities.float().var(dim=1, unbiased=False)
    flat = variance.flatten(1)
    pixel_count = flat.shape[1]
    keep = max(int(settings["uncertainty_min_pixels"]),
               round((1 - settings["uncertainty_quantile"]) * pixel_count))
    indices = torch.topk(flat, k=min(pixel_count, max(1, keep)), dim=1).indices
    region = torch.zeros_like(flat, dtype=torch.bool).scatter_(1, indices, True).view_as(variance)
    radius = settings["boundary_dilation"]
    if settings["include_prediction_boundary"]:
        mean_mask = probabilities.mean(1) >= threshold
        region |= dilate(boundary(mean_mask), radius).bool()
    if settings["include_target_boundary"]:
        region |= dilate(boundary(target), radius).bool()
    return region


def hard_dice(prediction, truth, region):
    tp = (prediction & truth & region).float().sum(dim=(2, 3, 4))
    fp = (prediction & ~truth & region).float().sum(dim=(2, 3, 4))
    fn = (~prediction & truth & region).float().sum(dim=(2, 3, 4))
    return (2 * tp + EPSILON) / (2 * tp + fp + fn + EPSILON)


def regional_boundary_f1(prediction, truth, region, tolerance):
    batch, group = prediction.shape[:2]
    prediction_flat = prediction.flatten(0, 1).float()
    truth_flat = truth.expand_as(prediction).flatten(0, 1).float()
    region_flat = region.expand_as(prediction).flatten(0, 1).float()
    pred_boundary = boundary(prediction_flat)
    gt_boundary = boundary(truth_flat)
    pred_dilated = dilate(pred_boundary, tolerance)
    gt_dilated = dilate(gt_boundary, tolerance)
    dims = (1, 2, 3)
    precision = ((pred_boundary * gt_dilated * region_flat).sum(dims)
                 / ((pred_boundary * region_flat).sum(dims) + EPSILON))
    recall = ((gt_boundary * pred_dilated * region_flat).sum(dims)
              / ((gt_boundary * region_flat).sum(dims) + EPSILON))
    return (2 * precision * recall / (precision + recall + EPSILON)).view(batch, group)


@torch.no_grad()
def score(probabilities, target, settings, threshold):
    region = uncertainty_region(probabilities, target, settings, threshold)[:, None]
    truth = (target > 0.5)[:, None]
    prediction = probabilities >= threshold
    whole_dice = hard_dice(prediction, truth, torch.ones_like(truth))
    regional_dice = hard_dice(prediction, truth, region)
    bf1 = regional_boundary_f1(prediction, truth, region, settings["boundary_tolerance"])
    return (settings["whole_dice"] * whole_dice + settings["regional_dice"] * regional_dice
            + settings["regional_boundary_f1"] * bf1)
