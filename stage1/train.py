"""Train, prepare, or evaluate Stage 1 with a dataset profile."""

import argparse
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from config import DATASETS, confined, load
from dit.checkpoint import load_checkpoint, save_checkpoint
from dit.correction import SGPDiffCorrectionDiT
from dit.scheduler import DiffusionScheduler
from segmentation import Setup, autocast, preserve_rng, sha256
from segmentation_metrics import hard_dice
from stage1.objectives import one_step_losses


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_model(path, model, scheduler, step, settings):
    temporary = path.with_suffix(".pt.tmp")
    save_checkpoint(temporary, model, scheduler, step, settings)
    temporary.replace(path)


def initialize(setup):
    config = setup.config
    model = SGPDiffCorrectionDiT(**config["model"]).to(setup.device)
    scheduler = DiffusionScheduler(**config.get("scheduler", {})).to(setup.device)
    weights = confined(config["train"]["vae_checkpoint"])
    vae = torch.load(weights, map_location="cpu", weights_only=True)
    if vae.get("stage") != "mask_vae_pretrain":
        raise ValueError(f"Invalid VAE checkpoint: {weights}")
    model.mask_encoder.load_state_dict(vae["encoder_state"], strict=True)
    model.proposal_encoder.load_state_dict(vae["encoder_state"], strict=True)
    model.mask_decoder.load_state_dict(vae["decoder_state"], strict=True)
    model.mask_encoder.requires_grad_(False)
    model.mask_decoder.requires_grad_(False)
    return model, scheduler


def learning_rate_scale(index, warmup, total):
    if warmup > 0 and index < warmup:
        return float(index + 1) / warmup
    fraction = min(1.0, max(0.0, (index - warmup) / max(1, total - warmup)))
    return 0.5 * (1 + math.cos(math.pi * fraction))


def sampled_batches(length, batch, seed, sampler, steps):
    generator = torch.Generator().manual_seed(seed)
    epoch, consumed = 0, 0
    while consumed < steps:
        if sampler == "torch":
            order = torch.randperm(length, generator=generator).tolist()
        elif sampler == "python":
            order = list(range(length))
            random.Random(seed + epoch).shuffle(order)
        else:
            raise ValueError(f"Unknown window sampler: {sampler}")
        for offset in range(0, length, batch):
            if consumed >= steps:
                break
            yield order[offset:offset + batch]
            consumed += 1
        epoch += 1


def flip(tensors, probability):
    if not probability:
        return tensors
    batch, device = len(tensors[0]), tensors[0].device
    hflip = (torch.rand(batch, device=device) < probability)[:, None, None, None]
    vflip = (torch.rand(batch, device=device) < probability)[:, None, None, None]
    return [torch.where(vflip, h.flip(-2), h)
            for h in (torch.where(hflip, value.flip(-1), value) for value in tensors)]


def forward_loss(model, scheduler, batch, settings):
    image, proposal, feature, target = flip(batch, settings.get("flip_probability", 0.0))
    ta = torch.full((len(image),), settings["t_add"], device=image.device, dtype=torch.long)
    td = torch.full_like(ta, settings["t_diff"])
    scale = settings["noise_scale"]
    if settings.get("sample_fixed_noise", False):
        scale = torch.empty(len(image), device=image.device).uniform_(scale, scale)
    with autocast(image.device, settings.get("precision", "bf16")):
        out = scheduler.one_step(model, image, proposal, feature, ta, td,
                                 noise_scale=scale, deterministic_latent=True)
        with torch.no_grad():
            gt_latent, _, _ = model.encode_mask(target, deterministic=True)
        losses = one_step_losses(out, target, gt_latent, scheduler, dice_weight=settings["dice_weight"],
                                 ce_weight=settings["ce_weight"], epsilon_weight=settings["epsilon_weight"])
    return losses, target


def save_resume(path, model, optimizer, step, best, best_noisy, settings):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step, best=best,
                    best_noisy=best_noisy, settings=settings,
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                    python_rng=random.getstate(), numpy_rng=np.random.get_state()), temporary)
    temporary.replace(path)


def train(setup, *, resume=False, preflight=False, stop_after=None):
    settings = setup.config["train"]
    eval_cfg = setup.config["evaluate"]
    total = settings["steps"]
    limit = stop_after if stop_after is not None else total
    output = setup.output
    run_state = output / "resume.pt"
    log = output / "history.jsonl"
    if resume != run_state.exists() or (log.exists() and not resume and not preflight):
        raise ValueError("Choose a fresh output or resume its saved optimizer state.")
    if setup.config["teacher"].get("prepare_before_training", False) and not preflight:
        setup.prepare("train")
        setup.prepare("test")
    train_data = setup.data("train")
    test_data = setup.data("test")
    model, scheduler = initialize(setup)
    parameters = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    start, best, best_noisy = 0, None, None
    if resume:
        state = torch.load(run_state, map_location="cpu", weights_only=False)
        if state.get("settings", setup.config) != setup.config:
            raise ValueError("The recovery state belongs to a different Stage 1 configuration.")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start, best = state["step"], state["best"]
        best_noisy = state.get("best_noisy")
        rows = [line for line in log.read_text().splitlines() if json.loads(line)["step"] <= start]
        temporary = log.with_suffix(".tmp")
        temporary.write_text("".join(line + "\n" for line in rows))
        temporary.replace(log)
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
    if limit <= start:
        raise ValueError(f"Requested stop step must exceed last saved step {start}.")
    batches = sampled_batches(len(train_data.keys), settings["batch_size"], settings.get("seed", 1),
                              settings["sampler"], limit)
    started = time.monotonic()
    interrupted = False

    def request_stop(*_):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    completed = start
    for step, indices in enumerate(batches, 1):
        if step <= start:
            continue
        with preserve_rng():
            batch = train_data.batch(indices)
        if setup.config["teacher"].get("prepare_before_training", False) and setup.conditions.teacher is not None:
            setup.conditions.release()
        lr = settings["learning_rate"] * learning_rate_scale(step - 1, settings["warmup_steps"], total)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        losses, target = forward_loss(model, scheduler, batch, settings)
        loss = losses["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite Stage 1 loss at step {step}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(parameters, settings.get("clip", 1), error_if_nonfinite=True)
        record = dict(step=step, lr=lr, grad_norm=float(grad),
                      dice=float(hard_dice(losses["segmentation_probability"].detach(), target).mean()),
                      **{name: float(losses[name].detach()) for name in ("loss", "dice_loss", "ce_loss", "epsilon_mse")})
        del batch, losses, target, loss
        if preflight:
            write_json(output / "PREFLIGHT.json", record)
            print(json.dumps(record), flush=True)
            return
        optimizer.step()
        completed = step
        if step % settings.get("log_every", 100) == 0:
            print(json.dumps(dict(record, elapsed_seconds=time.monotonic() - started)), flush=True)
        with log.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        scheduled = eval_cfg.get("eval_during_training", True) and step % settings["evaluate_every"] == 0
        if scheduled:
            report = setup.evaluate(model, scheduler, test_data, step, noise_scale=eval_cfg.get("noise_scale", 0),
                                    topology=eval_cfg.get("topology", False))
            if eval_cfg.get("additional_noise_scale") is not None:
                noises = setup.evaluate(
                    model, scheduler, test_data, step, noise_scale=eval_cfg["additional_noise_scale"])
                report["additional_noise"] = noises
                if best_noisy is None or noises["mean_Dice"] > best_noisy["mean_Dice"]:
                    best_noisy = {"step": step, "mean_Dice": noises["mean_Dice"]}
                    save_model(output / "model_best_noise1.pt", model, scheduler, step, settings)
            write_json(output / f"TEST_step{step:05d}.json", report)
            if best is None or report["mean_Dice"] > best["mean_Dice"]:
                best = {"step": step, "mean_Dice": report["mean_Dice"]}
                save_model(output / "model_best.pt", model, scheduler, step, settings)
        if step % settings["save_every"] == 0 or step == limit or interrupted:
            save_model(output / "model_last.pt", model, scheduler, step, settings)
        recovery_every = settings.get("recovery_every", settings["save_every"])
        if step % recovery_every == 0 or step == limit or interrupted:
            save_resume(run_state, model, optimizer, step, best, best_noisy, setup.config)
        if interrupted:
            break
    if completed == total:
        checkpoint = output / "model_final.pt"
        (output / "model_last.pt").replace(checkpoint)
        del optimizer, parameters, model, scheduler
        setup.conditions.release()
        model, scheduler, payload = load_checkpoint(checkpoint, setup.device)
        model.eval().requires_grad_(False)
        model.gradient_checkpointing = False
        del payload
        report = setup.evaluate(model, scheduler, test_data, total, noise_scale=eval_cfg.get("noise_scale", 0),
                                topology=eval_cfg.get("topology", False))
        report.update(checkpoint=str(checkpoint), sha256=sha256(checkpoint), fresh_independent_reload=True)
    else:
        report = dict(step=completed, status="stopped" if interrupted else "partial",
                      best=best, checkpoint=str(output / "model_last.pt"))
    write_json(output / "FINAL_RESULTS.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cases", type=int)
    parser.add_argument("--split", choices=("train", "test"))
    parser.add_argument("--stop-after", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    _, profile = load(args.dataset, args.config)
    config = profile["stage1"]
    if args.checkpoint and not args.evaluate or args.cases is not None and not args.evaluate:
        parser.error("--checkpoint and --cases require --evaluate.")
    if args.split and not args.prepare:
        parser.error("--split requires --prepare.")
    if args.cases is not None and not 1 <= args.cases <= config["dataset"]["test_count"]:
        parser.error("--cases must fit the TEST split.")
    if args.stop_after is not None and not 1 <= args.stop_after <= config["train"]["steps"]:
        parser.error("--stop-after must fit the training schedule.")
    if not torch.cuda.is_available():
        parser.error("Stage 1 requires a visible CUDA GPU.")
    output = confined(args.output or f"runs/{args.dataset}/stage1")
    setup = Setup(config, output, data_root=args.data_root or profile["data_dir"], cache_root=args.cache_root)
    setup.configure()
    if args.prepare:
        for split in (args.split,) if args.split else ("train", "test"):
            setup.prepare(split)
        return
    output.mkdir(parents=True, exist_ok=True)
    if args.evaluate:
        setup.prepare("test", args.cases)
        checkpoint = confined(args.checkpoint or config["evaluate"]["checkpoint"])
        model, scheduler, payload = load_checkpoint(checkpoint, setup.device)
        step = payload["step"]
        del payload
        model.eval().requires_grad_(False)
        model.gradient_checkpointing = False
        report = setup.evaluate(model, scheduler, "test", step, noise_scale=config["evaluate"].get("noise_scale", 0),
                                case_count=args.cases, topology=config["evaluate"].get("topology", False))
        report.update(checkpoint=str(checkpoint), sha256=sha256(checkpoint), fresh_independent_reload=True)
        write_json(output / "TEST_noise0.json", report)
        print(f"{args.dataset} Stage 1 Dice {100 * report['mean_Dice']:.8f}%", flush=True)
    else:
        train(setup, resume=args.resume, preflight=args.preflight, stop_after=args.stop_after)


if __name__ == "__main__":
    main()
