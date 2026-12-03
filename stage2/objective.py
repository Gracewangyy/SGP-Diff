"""Candidate re-encoding, epsilon preference loss, and reference KL."""

import torch
import torch.nn.functional as F

from segmentation import autocast
from segmentation_metrics import mask_probability

from .pairing import select


@torch.no_grad()
def generate_candidates(reference, scheduler, batch, config, index):
    image, proposal, feature, target = batch
    t_add = torch.full((len(image),), config["t_add"], dtype=torch.long, device=image.device)
    t_diff = torch.full_like(t_add, config["t_diff"])
    shape = (len(image), reference.latent_channels, *reference.latent_shape)
    candidates = []
    for candidate in range(config["pool_size"]):
        generator = torch.Generator(device=image.device.type)
        generator.manual_seed(config["seed"] + index * 100_003 + candidate * 1009)
        noise = torch.randn(shape, device=image.device, dtype=torch.float32, generator=generator)
        noise = noise * config["first_noise_scale"]
        with autocast(image.device, config["precision"]):
            result = scheduler.one_step(reference, image, proposal, feature, t_add, t_diff,
                                        noise=noise, deterministic_latent=True)
        candidates.append(mask_probability(result["mask_logit"]).float())
    probabilities = torch.stack(candidates, dim=1)
    return select(probabilities, target, config)


def reference_output_kl(policy_logits, reference_logits):
    """Average KL(reference‖policy) over classes present in the reference labels."""
    reference_prob = torch.softmax(reference_logits.detach().float(), dim=1)
    policy_log_prob = torch.log_softmax(policy_logits.float(), dim=1)
    pixel_kl = F.kl_div(policy_log_prob, reference_prob, reduction="none").sum(dim=1)
    labels = reference_prob.argmax(1)
    class_losses = []
    for label in (0, 1):
        values = pixel_kl[labels == label]
        if values.numel():
            class_losses.append(values.mean())
    return torch.stack(class_losses).mean()


def zero_noise_kl(policy, reference, scheduler, image, proposal, feature, times, config, index):
    t_add, t_diff = times
    generator = torch.Generator(device=image.device.type)
    generator.manual_seed(config["seed"] + config["kl_seed_offset"] + index * config["kl_seed_step_stride"])
    full_batch = config["kl_windows"] == "batch"
    precision = config["precision"]
    if full_batch:
        shape = (len(image), reference.latent_channels, *reference.latent_shape)
        kl_noise = torch.randn(shape, device=image.device, generator=generator) * 0.0
        with autocast(image.device, precision):
            policy_logits = scheduler.one_step(policy, image, proposal, feature, t_add, t_diff,
                                               noise=kl_noise, deterministic_latent=True)["mask_logit"]
        with torch.no_grad(), autocast(image.device, precision):
            reference_logits = scheduler.one_step(reference, image, proposal, feature, t_add, t_diff,
                                                  noise=kl_noise, deterministic_latent=True)["mask_logit"]
    else:
        with torch.no_grad(), autocast(image.device, precision):
            frozen = scheduler.one_step(reference, image, proposal, feature, t_add, t_diff,
                                        noise_scale=0.0, deterministic_latent=True, generator=generator)
        reference_logits = frozen["mask_logit"]
        with autocast(image.device, precision):
            noisy = frozen["noisy_proposal"]
            epsilon = policy(noisy, t_diff, frozen["image_condition"], feature)
            policy_logits = policy.decode_mask(scheduler.restore_from_epsilon(noisy, epsilon, t_diff))
    return reference_output_kl(policy_logits, reference_logits)


def batch_loss(policy, reference, scheduler, batch, config, index, group=None):
    """Return the shared loss and auditable candidate statistics for one attempted batch."""
    image, proposal, feature, _ = batch
    group = generate_candidates(reference, scheduler, batch, config, index) if group is None else group
    valid = group["valid"]
    probability, reward = group["probabilities"], group["rewards"]
    reward_spans = reward.max(1).values - reward.min(1).values
    dice = group["dice"]
    audit = dict(valid_groups=int(valid.sum()), selected=group["indices"].tolist(), valid=valid.tolist(),
                 reward_spans=reward_spans.tolist(), selection=group["audit"],
                 candidate_dice_span_pp=float((dice.max(1).values - dice.min(1).values).mean() * 100))
    accepted_only = config["kl_windows"] == "accepted"
    if accepted_only:
        if not audit["valid_groups"]:
            return image.new_zeros(()), dict(audit, preference_loss=0.0, reference_KL=0.0,
                                             actual_eta_target_reference_epsilon_rms=None, group_scores=[])
        image, proposal, feature, probability, reward = (
            value[valid] for value in (image, proposal, feature, probability, reward)
        )
        valid = valid[valid]
    precision = config["precision"]
    t_add = torch.full((len(image),), config["t_add"], dtype=torch.long, device=image.device)
    t_diff = torch.full_like(t_add, config["t_diff"])
    with torch.no_grad(), autocast(image.device, precision):
        image_condition = reference.encode_image(image)
        centered = reward - reward.mean(1, keepdim=True)
        advantage = centered / reward.std(1, keepdim=True, unbiased=False).clamp_min(config["std_floor"])
        if accepted_only:
            reward_has_spread = reward.max(1, keepdim=True).values > reward.min(1, keepdim=True).values
            advantage = torch.where(reward_has_spread, advantage, torch.zeros_like(advantage))
    score = torch.zeros(len(image), device=image.device, dtype=torch.float32)
    target_rms = []
    for candidate in range(config["group_size"]):
        with torch.no_grad(), autocast(image.device, precision):
            latent, _, _ = reference.encode_mask(probability[:, candidate], deterministic=False)
        noise_seed = (config["seed"] + config["second_seed_offset"] + index * config["second_seed_step_stride"]
                      + candidate * config["second_seed_candidate_stride"])
        generator = torch.Generator(device=image.device.type).manual_seed(noise_seed)
        actual_eta = (torch.randn(latent.shape, device=image.device, dtype=torch.float32, generator=generator)
                      * config["second_noise_scale"])
        noisy = scheduler.add_noise(latent.float().detach(), actual_eta, t_add)
        if accepted_only:
            with torch.no_grad(), autocast(image.device, precision):
                reference_eps = reference(noisy, t_diff, image_condition, feature)
            with autocast(image.device, precision):
                policy_eps = policy(noisy, t_diff, image_condition, feature)
        else:
            with autocast(image.device, precision):
                policy_eps = policy(noisy, t_diff, image_condition, feature)
            with torch.no_grad(), autocast(image.device, precision):
                reference_eps = reference(noisy, t_diff, image_condition, feature)
        policy_square = (policy_eps.float() - actual_eta).square().flatten(1)
        reference_square = (reference_eps.float() - actual_eta).square().flatten(1)
        if accepted_only:
            difference = (policy_square - reference_square).mean(1)
        else:
            difference = policy_square.mean(1) - reference_square.mean(1)
        score = score + advantage[:, candidate] * difference
        target_rms.append(float(reference_square.mean().sqrt()))
    per_group = F.softplus(config["omega"] * score)
    preference = (per_group * valid).sum() / valid.sum().clamp_min(1)
    kl = zero_noise_kl(policy, reference, scheduler, image, proposal, feature, (t_add, t_diff), config, index)
    total = preference + config["kl_weight"] * kl
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite preference plus KL loss.")
    return total, dict(audit, preference_loss=float(preference.detach()), reference_KL=float(kl.detach()),
                       actual_eta_target_reference_epsilon_rms=sum(target_rms) / len(target_rms),
                       group_scores=score.detach().tolist())
