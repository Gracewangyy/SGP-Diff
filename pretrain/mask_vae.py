"""Common mask-only VAE training and deterministic reconstruction evaluation."""

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from mask_vae_model import MaskDecoder, MaskVAEEncoder
from segmentation_metrics import mask_probability, soft_dice_loss

from .common import append_json, package_path, sha256, training_output, write_json
from .data import MaskDataset


def lr_scale(step, warmup, total, fixed_monitor=False):
    if step <= warmup:
        return step / max(1, warmup)
    # Legacy protocols count the cosine's first post-warmup update differently.
    cosine_step = step if fixed_monitor else step - 1
    progress = (cosine_step - warmup) / max(1, total - warmup)
    return .5 * (1 + math.cos(math.pi * progress))


def forward(encoder, decoder, target, precision, kl_weight, sample=True):
    with torch.autocast(target.device.type, dtype=torch.bfloat16,
                        enabled=target.is_cuda and precision == 'bf16'):
        mu, logvar = encoder(target)
        latent = mu + torch.exp(.5 * logvar) * torch.randn_like(mu) if sample else mu
        logits = decoder(latent)
        dice = soft_dice_loss(logits, target)
        ce = F.cross_entropy(logits.float(), target[:, 0].long())
        kl = -.5 * (1 + logvar - mu.square() - logvar.exp()).mean()
        loss = dice + ce + kl_weight * kl
    return loss, dice, ce, kl, logits


@torch.no_grad()
def measure(encoder, decoder, dataset, indices, device, settings):
    encoder.eval()
    decoder.eval()
    rows = []
    for i in indices:
        target = dataset[i]['mask'][None].to(device)
        _, dice, _, _, logits = forward(encoder, decoder, target, settings['precision'],
                                       settings['kl_weight'], sample=False)
        pred = mask_probability(logits).float() >= .5
        truth = target > .5
        tp = (pred & truth).flatten(1).sum(1).float()
        denom = pred.flatten(1).sum(1) + truth.flatten(1).sum(1)
        name, _, _ = dataset.samples[i]
        rows.append(dict(case=name.rsplit('.', maxsplit=1)[0], window=i - dataset.first_sample[name],
                         hard_Dice=float(((2 * tp + 1e-8) / (denom + 1e-8)).mean()),
                         soft_Dice=1 - float(dice)))
    encoder.train()
    decoder.train()
    return dict(mean_Dice=float(np.mean([row['hard_Dice'] for row in rows])),
                mean_soft_Dice=float(np.mean([row['soft_Dice'] for row in rows])), rows=rows,
                scope=f'fixed{len(indices)}TRAIN_window_GT_self_reconstruction', not_segmentation_TEST=True,
                independent_validation=False, deterministic_mean=True)


def save_checkpoint(path, encoder, decoder, recon_dice, step, meta, fixed_monitor):
    payload = dict(stage='mask_vae_pretrain', step=step, image_size=meta['image_size'],
                   vae_base_channels=meta['vae_base_channels'], latent_channels=meta['latent_channels'],
                   encoder_state=encoder.state_dict(), decoder_state=decoder.state_dict(),
                   recon_dice=recon_dice, training_config=meta)
    if fixed_monitor:
        payload['recon_dice_source'] = (
            f"fixed{meta.get('monitor_windows', 32)}TRAIN windows deterministicmean hard-mask reconstruction"
        )
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def load_checkpoint(encoder, decoder, path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    encoder.load_state_dict(payload['encoder_state'], strict=True)
    decoder.load_state_dict(payload['decoder_state'], strict=True)
    return payload['step']


def run_vae(config, data_dir, output_dir, *, mode='train', evaluate=False, checkpoint=None, resume=None):
    settings = dict(config['train'])
    selection = settings.get('selection', 'sampled_batch_soft_dice')
    if selection not in {'sampled_batch_soft_dice', 'fixed_train_reconstruction'}:
        raise ValueError(f'Unknown Mask VAE selection: {selection}')
    fixed_monitor = selection == 'fixed_train_reconstruction'
    if checkpoint and not evaluate:
        raise ValueError('Mask VAE checkpoint requires evaluation mode')
    if mode not in {'preflight', 'train'} or (evaluate and mode == 'preflight') or (evaluate and resume):
        raise ValueError('Choose one Mask VAE operation: training, preflight, or evaluation')
    if evaluate and not fixed_monitor:
        raise ValueError('No fixed reconstruction cohort was recorded for this Mask VAE recipe')
    if resume and fixed_monitor:
        raise ValueError('The fixed-cohort VAE recipe initializes from scratch')

    data_dir, output = package_path(data_dir), training_output(output_dir)
    device = torch.device(settings.get('device', 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Mask VAE needs a visible CUDA GPU for this configuration')
    seed = int(settings.get('seed', 1))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if fixed_monitor:
        torch.set_num_threads(4)
    shape = settings['image_size']
    width, channels = settings['vae_base_channels'], settings['latent_channels']
    batch_size, total = settings['batch_size'], settings['max_steps']
    warmup, save_every = settings['warmup_steps'], settings['save_every']
    precision, kl_weight = settings['precision'], settings['kl_weight']
    base_lr = settings['learning_rate']
    clip = settings.get('gradient_clip', 1.)
    workers = settings.get('num_workers', 2)
    dataset = MaskDataset(data_dir, image_size=shape, stride=settings['train_stride'],
                          random_crops=settings.get('random_crops', True), augment=settings.get('augment', True),
                          resize_to_image_size=settings.get('resize_to_image_size', False),
                          sliding_windows=settings.get('sliding_windows', False),
                          crop_mask_before_threshold=fixed_monitor)
    encoder = MaskVAEEncoder(width, channels).to(device)
    decoder = MaskDecoder(channels, width).to(device)
    parameters = list(encoder.parameters()) + list(decoder.parameters())
    indices = sorted(random.Random(seed).sample(range(len(dataset)), settings.get('monitor_windows', 32))) if fixed_monitor else []
    if evaluate:
        path = package_path(checkpoint or config['checkpoint'])
        step = load_checkpoint(encoder, decoder, path)
        result = measure(encoder, decoder, dataset, indices, device, settings)
        result.update(step=step, checkpoint=str(path), SHA256=sha256(path), fresh_reload=True)
        write_json(output / 'TRAIN_RECONSTRUCTION.json', result)
        return 0
    if resume:
        load_checkpoint(encoder, decoder, package_path(resume))
    optimizer = torch.optim.AdamW(parameters, lr=base_lr, weight_decay=settings['weight_decay'])
    if mode == 'preflight':
        target = torch.stack([dataset[index]['mask'] for index in range(batch_size)]).to(device)
        rows = []
        for i in range(4):
            optimizer.zero_grad(set_to_none=True)
            loss, _, _, _, logits = forward(encoder, decoder, target, precision, kl_weight)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, clip)
            if logits.shape != (batch_size, 2, shape, shape) or not (torch.isfinite(loss) and torch.isfinite(norm) and norm > 0):
                raise ValueError(f'Invalid Mask VAE preflight at step {i + 1}')
            optimizer.step()
            rows.append(dict(step=i + 1, loss=float(loss.detach()), preclip_gradient_norm=float(norm)))
        write_json(output / 'PREFLIGHT.json', dict(status='passed', updates_discarded=True, rows=rows,
                                                 physical_batch=batch_size))
        return 0
    if (output / 'training_history.jsonl').is_file():
        raise FileExistsError(f'Mask VAE training history already exists in {output}')
    settings.update(data_dir=str(data_dir), output_dir=str(output))
    write_json(output / 'training_config.json', settings)
    if fixed_monitor:
        write_json(output / 'TRAIN_MONITOR.json', dict(indices=indices, not_independent_validation=True))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers,
                        pin_memory=device.type == 'cuda', persistent_workers=fixed_monitor and workers > 0,
                        generator=torch.Generator().manual_seed(seed) if fixed_monitor else None)
    step, visits, best_dice = 0, 0, -float('inf')
    progress = tqdm(total=total, desc='Mask VAE pretraining')
    while step < total:
        for batch in loader:
            step += 1
            target = batch['mask'].to(device, non_blocking=True)
            visits += len(target)
            lr = base_lr * lr_scale(step, warmup, total, fixed_monitor)
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            loss, dice_loss, ce, kl, logits = forward(encoder, decoder, target, precision, kl_weight)
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, clip))
            if not (torch.isfinite(loss) and math.isfinite(norm)):
                raise ValueError(f'Invalid Mask VAE loss/gradient at step {step}')
            optimizer.step()
            if fixed_monitor:
                optimizer.zero_grad(set_to_none=True)
            dice = 1 - float(dice_loss.detach()) if fixed_monitor else float(1 - soft_dice_loss(logits.detach(), target))
            append_json(output / 'training_history.jsonl', dict(step=step, loss=float(loss.detach()), LR=lr,
                        training_batch_soft_Dice=dice, CE=float(ce.detach()), posterior_KL=float(kl.detach()),
                        gradient_norm=norm, image_visits=visits))
            progress.update(1)
            progress.set_postfix(loss=f'{loss.item():.4f}', recon_dice=f'{dice:.4f}')
            if step % settings['log_every'] == 0:
                tqdm.write(f'Mask VAE step {step}: loss={loss.item():.6f}, recon_dice={dice:.6f}, kl={kl.item():.6f}')
            if step % save_every == 0 or step == total:
                if fixed_monitor:
                    result = measure(encoder, decoder, dataset, indices, device, settings)
                    result['step'] = step
                    append_json(output / 'selection_history.jsonl', result)
                    dice = result['mean_Dice']
                save_checkpoint(output / 'mask_vae_latest.pt', encoder, decoder, dice, step, settings, fixed_monitor)
                if dice > best_dice:
                    best_dice = dice
                    save_checkpoint(output / 'mask_vae_best.pt', encoder, decoder, dice, step, settings, fixed_monitor)
                if fixed_monitor:
                    temp = output / 'optimizer_and_rng_latest.pt.tmp'
                    torch.save(dict(step=step, optimizer=optimizer.state_dict(), torch_RNG=torch.get_rng_state(),
                                    CUDA_RNG=torch.cuda.get_rng_state_all()), temp)
                    temp.replace(output / 'optimizer_and_rng_latest.pt')
            if step >= total:
                break
    progress.close()
    best_path = output / 'mask_vae_best.pt'
    summary = dict(status='completed', steps=step, selected_checkpoint=str(best_path),
                   selected_SHA256=sha256(best_path), best_reconstruction_Dice=best_dice, actual_image_visits=visits)
    if fixed_monitor:
        save_checkpoint(output / 'mask_vae_final.pt', encoder, decoder, dice, step, settings, fixed_monitor)
        reloads = {}
        for tag in ('best', 'final'):
            path = output / f'mask_vae_{tag}.pt'
            reloaded_step = load_checkpoint(encoder, decoder, path)
            result = measure(encoder, decoder, dataset, indices, device, settings)
            result.update(step=reloaded_step, checkpoint=str(path), SHA256=sha256(path), fresh_reload=True)
            reloads[tag] = result
        summary['reloads'] = reloads
    write_json(output / 'FINAL_RESULTS.json', summary)
    print(f'Mask VAE complete at step {step}, best reconstruction Dice {best_dice:.6f}', flush=True)
    return 0
