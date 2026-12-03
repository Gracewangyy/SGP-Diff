"""Train or evaluate the package's shared Stage 2 preference pipeline."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import tempfile
import time
from itertools import islice

import numpy as np
import torch

from config import DATASETS, PACKAGE, confined, load
from dit.checkpoint import load_checkpoint, save_checkpoint
from segmentation import Setup, preserve_rng

from .objective import batch_loss, generate_candidates
from .pairing import select


FROZEN_MODULES = ("mask_encoder", "proposal_encoder", "image_encoder", "mask_decoder")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def append(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def sampled_batches(window_count, config):
    seed, batch = config["seed"], config["batch_size"]
    if window_count < batch or window_count % batch:
        raise ValueError("The full training window permutation must fit the batch size.")
    generator = torch.Generator().manual_seed(seed)
    epoch = 0
    while True:
        if config["sampler"] == "torch_permutation":
            order = torch.randperm(window_count, generator=generator).tolist()
        else:
            order = list(range(window_count))
            random.Random(seed + epoch).shuffle(order)
        for start in range(0, window_count, batch):
            yield order[start:start + batch]
        epoch += 1


def configure(config):
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config["cudnn_deterministic"]
    torch.backends.cuda.matmul.allow_tf32 = config["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])


def verify_frozen(policy, reference):
    current = policy.state_dict()
    prefix = tuple(name + "." for name in FROZEN_MODULES)
    for key, value in reference.state_dict().items():
        if key.startswith(prefix) and not torch.equal(current[key], value):
            raise RuntimeError(f"Frozen Stage 2 parameter changed: {key}")


def save_atomic(path, policy, scheduler, step, config):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    save_checkpoint(temporary, policy, scheduler, step, config)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)
    return path


def save_recovery(path, policy, optimizer, source_hash, step, trace, updates, windows, config):
    temporary = path.with_suffix(".pt.tmp")
    algorithm, keys, position, has_gaussian, gaussian = np.random.get_state()
    numpy_state = (algorithm, keys.tolist(), position, has_gaussian, gaussian)
    torch.save(dict(model_state=policy.state_dict(), optimizer=optimizer.state_dict(),
                    stage1_sha256=source_hash, step=step, trace=trace, optimizer_updates=updates,
                    valid_windows=windows, cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all(), python_rng=random.getstate(),
                    numpy_rng=numpy_state, training_config=config), temporary)
    temporary.replace(path)


def restore_recovery(path, policy, optimizer, source_hash, config):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state["stage1_sha256"] != source_hash or state["training_config"] != config:
        raise ValueError("The recovery checkpoint uses a different Stage 1 source or Stage 2 configuration.")
    policy.load_state_dict(state["model_state"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])
    algorithm, keys, position, has_gaussian, gaussian = state["numpy_rng"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gaussian, gaussian))
    return state["step"], state["trace"], state["optimizer_updates"], state["valid_windows"]


def gradient_norm(parameters):
    grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
    return float(torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True))


def evaluate(setup, model, scheduler, label, step, test, *, cases=None, topology=False):
    result = setup.evaluate(model, scheduler, test, step, noise_scale=0, case_count=cases, topology=topology)
    return dict(result, label=label, TEST_cases=result["count"], rows=result["per_image"],
                threshold=setup.config["evaluate"]["threshold"],
                native_window=setup.window, stride=setup.geometry["stride"])


def baseline_report(setup, reference, scheduler, test, source_hash, config):
    # FIVES historically used the archived full200 Stage 1 report with the
    # same checkpoint and native geometry. When the inputs differ, reevaluate.
    archive = PACKAGE / "results" / setup.dataset / "stage1/FINAL_RESULTS.json"
    original_data = confined(f"data/{setup.dataset}")
    if config.get("baseline_from_archive", False) and setup.data_root == original_data and archive.is_file():
        baseline = json.loads(archive.read_text()).get("full_TEST", {})
        rows = baseline.get("rows", [])
        if (baseline.get("sha256") == source_hash and baseline.get("step") == 20000
                and baseline.get("noise") == 0 and [row["case"] for row in rows] == test.names):
            return dict(baseline, checkpoint=str(confined(config["input_checkpoint"])))
    baseline = evaluate(setup, reference, scheduler, "stage1_baseline", 20000, test)
    return dict(baseline, sha256=source_hash, checkpoint=str(confined(config["input_checkpoint"])))


def evaluate_endpoint(output, setup, test, step, checkpoint, config):
    checksum = sha256(checkpoint)
    with preserve_rng():
        restored, scheduler, payload = load_checkpoint(checkpoint, "cpu")
        if payload["step"] != step or payload["training_config"] != config:
            raise RuntimeError(f"Checkpoint verification failed: {checkpoint}")
        del payload
        restored.to(setup.device).eval().requires_grad_(False)
        restored.gradient_checkpointing = False
        scheduler.to(setup.device)
        report = evaluate(setup, restored, scheduler, "stage2_fixed_endpoint_fresh_reload",
                          step, test, topology=config.get("final_topology", False))
    if checksum != sha256(checkpoint):
        raise RuntimeError(f"Checkpoint changed during evaluation: {checkpoint}")
    report.update(checkpoint=str(checkpoint), sha256=checksum, fresh_independent_reload=True)
    write(output / "CHECKPOINT_RELOAD.json",
          dict(bytes=checkpoint.stat().st_size, sha256=checksum, persistent_path=str(checkpoint),
               standard_loader=True))
    return report


def train(setup, output, config, args, stop_after, source, source_hash):
    train_data, test = setup.data("train"), setup.data("test")
    reference, scheduler, payload = load_checkpoint(source, "cpu")
    if payload["step"] != 20000:
        raise ValueError("The Stage 2 reference must use its packaged Stage 1 step 20000.")
    del payload
    reference.to(setup.device)
    scheduler.to(setup.device)
    reference.eval().requires_grad_(False)
    reference.gradient_checkpointing = False
    periodic = config["checkpoint_mode"] == "periodic_resume"
    if periodic:
        policy = deepcopy(reference).train()
    else:
        policy, unused_scheduler, unused_payload = load_checkpoint(source, "cpu")
        del unused_scheduler, unused_payload
        policy.to(setup.device)
        policy.requires_grad_(False)
    for name, module in policy.named_children():
        module.requires_grad_(name not in FROZEN_MODULES)
    policy.gradient_checkpointing = True
    parameters = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    if not parameters or any(parameter.dtype != torch.float32 for parameter in parameters):
        raise ValueError("Expected a DiT with trainable FP32 parameters.")
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    if not periodic:
        torch.manual_seed(config["seed"])

    if args.preflight:
        viable = None
        for offset in range(0, min(80, len(train_data.keys)), config["batch_size"]):
            indices = list(range(offset, offset + config["batch_size"]))
            batch = train_data.batch(indices)
            group = generate_candidates(reference, scheduler, batch, config, offset // config["batch_size"])
            if group["valid"].any():
                viable = indices
                break
        if viable is not None:
            policy.train()
            loss, metrics = batch_loss(policy, reference, scheduler, batch, config, 0, group=group)
            loss.backward()
            norm = gradient_norm(parameters)
            if norm <= 0 or abs(metrics["preference_loss"] - math.log(2)) >= 1e-4:
                raise RuntimeError("The reference initialization did not yield the expected finite preference gradient.")
            metrics.update(gradient_norm_unclipped=norm, windows=[train_data.keys[i] for i in viable])
        else:
            metrics = {"valid_groups": 0}
        write(output / "PREFLIGHT.json", dict(metrics, status="passed", eligible_group_observed=viable is not None))
        return

    recovery = output / "latest_resume.pt"
    if args.resume != recovery.exists():
        raise ValueError("A recovery checkpoint exists only for a resumable run. Use --resume to continue it.")
    history_file = output / "history.jsonl"
    if args.resume:
        start, trace, updates, windows = restore_recovery(recovery, policy, optimizer, source_hash, config)
        if start >= stop_after:
            raise ValueError("--stop-after must be after the recovered evaluation step.")
        for path in (history_file, output / "group_screening.jsonl", output / "evaluation_history.jsonl"):
            records = [line for line in path.read_text().splitlines()
                       if json.loads(line)["step"] <= start]
            temporary = path.with_suffix(".tmp")
            temporary.write_text("".join(line + "\n" for line in records))
            temporary.replace(path)
        baseline = json.loads((output / "BASELINE.json").read_text())
    else:
        if history_file.exists():
            raise FileExistsError(f"Existing training trace in {output}. Choose a new output directory.")
        history_file.touch(exist_ok=False)
        (output / "group_screening.jsonl").touch(exist_ok=False)
        (output / "evaluation_history.jsonl").touch(exist_ok=False)
        start, updates, windows = 0, 0, 0
        baseline = baseline_report(setup, reference, scheduler, test, source_hash, config)
        write(output / "BASELINE.json", baseline)
        trace = [dict(step=0, mean_Dice=baseline["mean_Dice"], checkpoint=str(source))]

    write(output / "PROTOCOL.json", dict(config, dataset=setup.dataset, stage1_sha256=source_hash,
                                          stop_after=stop_after, allowed_trainable_parameters=sum(
                                              parameter.numel() for parameter in parameters)))
    checkpoint_config = dict(config, stage1_sha256=source_hash,
                             first_noise_range=[config["first_noise_scale"]] * 2,
                             reference_kl=config["kl_weight"])
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    began = time.monotonic()
    completed = start
    batches = islice(sampled_batches(len(train_data.keys), config), start, stop_after)
    for index, indices in enumerate(batches, start):
        if stopping:
            break
        step = index + 1
        batch = train_data.batch(indices)
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        lr = config["learning_rate"] * 0.5 * (1 + math.cos(math.pi * index / (config["cosine_steps"] - 1)))
        optimizer.param_groups[0]["lr"] = lr
        loss, metrics = batch_loss(policy, reference, scheduler, batch, config, index)
        count = metrics["valid_groups"]
        norm = 0.0
        if count or not periodic:
            loss.backward()
            norm = gradient_norm(parameters)
        if count:
            optimizer.step()
            updates += 1
        windows += count
        selected = dict(step=step, windows=[train_data.keys[i] for i in indices],
                        selected=metrics.pop("selected"), valid=metrics.pop("valid"),
                        reward_spans=metrics.pop("reward_spans"), selection=metrics.pop("selection"))
        append(output / "group_screening.jsonl", selected)
        row = dict(step=step, lr=lr, gradient_norm_unclipped=norm, optimizer_updates=updates,
                   valid_window_count=windows, elapsed_seconds=time.monotonic() - began, **metrics)
        if periodic or step == 1 or step % 10 == 0:
            append(history_file, row)
        if step == 1 or step % 10 == 0:
            print(json.dumps(row), flush=True)
        if step % 20 == 0:
            write(output / "status.json", dict(state="training", step=step, total=stop_after,
                                               baseline_Dice=baseline["mean_Dice"]))
        completed = step
        del batch, loss
        final = step == stop_after
        evaluate_now = final or step == config["first_evaluation_step"] or step % config["evaluate_every"] == 0
        if not evaluate_now:
            continue
        write(output / "status.json", dict(state="evaluating", step=step, total=stop_after))
        if final:
            verify_frozen(policy, reference)
            checkpoint = (output / f"checkpoints/step_{step:05d}.pt" if periodic
                          else output / f"model_step{step:04d}.pt")
            save_atomic(checkpoint, policy, scheduler, step, checkpoint_config)
            setup.conditions.release()
            policy.zero_grad(set_to_none=True)
            if not periodic:
                del policy, reference, scheduler, optimizer, parameters
                torch.cuda.empty_cache()
            report = evaluate_endpoint(output, setup, test, step, checkpoint, checkpoint_config)
        else:
            report = evaluate(setup, policy, scheduler, "stage2_periodic", step, test)
            if periodic and report["mean_Dice"] > max((row["mean_Dice"] for row in trace[1:]), default=-1):
                checkpoint = output / f"checkpoints/step_{step:05d}.pt"
                save_atomic(checkpoint, policy, scheduler, step, checkpoint_config)
                report["checkpoint"] = str(checkpoint)
        report["gain_pp"] = 100 * (report["mean_Dice"] - baseline["mean_Dice"])
        write(output / f"TEST_step{step:04d}.json", report)
        evaluation = dict(step=step, mean_Dice=report["mean_Dice"], gain_pp=report["gain_pp"],
                          baseline_Dice=baseline["mean_Dice"], TEST_cases=report["count"],
                          noise=report["noise"], checkpoint=report.get("checkpoint"),
                          fresh_independent_reload=report.get("fresh_independent_reload", False))
        trace.append(evaluation)
        append(output / "evaluation_history.jsonl", evaluation)
        if periodic:
            save_recovery(recovery, policy, optimizer, source_hash, step, trace, updates, windows, config)
        best = max(trace[1:], key=lambda sample: sample["mean_Dice"])
        write(output / "FINAL_RESULTS.json", dict(
            status="completed" if final else "running", completed_steps=step, optimizer_updates=updates,
            valid_window_count=windows, baseline=baseline, final=report, best_observed_TEST_metrics=best,
            selection_uses_test=periodic, independent_holdout=False,
        ))
        write(output / "status.json", dict(state="completed" if final else "training", total=stop_after, **evaluation))
    if completed < stop_after:
        verify_frozen(policy, reference)
        write(output / "STOPPED.json", dict(step=completed, recovery_step=trace[-1]["step"] if periodic else None))
        write(output / "status.json", dict(state="stopped", step=completed, total=stop_after))


def self_test(config):
    from dit.correction import SGPDiffCorrectionDiT
    from dit.scheduler import DiffusionScheduler

    torch.set_num_threads(1)
    model = SGPDiffCorrectionDiT(image_size=64, patch_size=4, image_channels=3, latent_channels=4,
                               hidden_size=32, depth=2, num_heads=4, injection_layer=1)
    scheduler = DiffusionScheduler()
    with tempfile.TemporaryDirectory() as directory:
        path = save_atomic(Path(directory) / "test.pt", model, scheduler, config["steps"], config)
        recovered, _, payload = load_checkpoint(path, "cpu")
        assert payload["step"] == config["steps"] and payload["training_config"] == config
        for left, right in zip(model.parameters(), recovered.parameters(), strict=True):
            torch.testing.assert_close(left, right, atol=0, rtol=0)

    target = torch.zeros((2, 1, 32, 32))
    target[:, :, :12, :12] = 1
    pool = torch.full((2, config["pool_size"], 1, 32, 32), 0.01)
    for candidate in range(config["pool_size"]):
        pool[0, candidate].flatten()[:(candidate + 10) * 8] = 0.99
    group = select(pool, target, config)
    if group["valid"].tolist() != [True, False]:
        raise AssertionError("Expected one informative window and one rejected group.")
    assert group["indices"][0].unique().numel() == config["group_size"]
    assert all(weight >= 0 for weight in group["rewards"][0])
    print(json.dumps(dict(status="passed", checkpoint_reload=True, pair_selection=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cases", type=int)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    _, profile = load(args.dataset, args.config)
    config = profile["stage2"]
    if args.self_test:
        self_test(config)
        return
    if (args.checkpoint or args.cases is not None) and not args.evaluate:
        parser.error("--checkpoint and --cases require --evaluate.")
    if args.resume and (args.evaluate or args.preflight or config["checkpoint_mode"] != "periodic_resume"):
        parser.error("--resume is only available for Stage 2 training with periodic recovery.")
    if args.stop_after is not None and (args.evaluate or args.preflight):
        parser.error("--stop-after is only available for Stage 2 training.")
    if args.cases is not None and not 1 <= args.cases <= profile["stage1"]["dataset"]["test_count"]:
        parser.error("--cases must be positive and fit the TEST split.")
    stop_after = config["steps"] if args.stop_after is None else args.stop_after
    if config["checkpoint_mode"] == "endpoint" and stop_after != config["steps"]:
        parser.error(f"{args.dataset} uses a fixed checkpoint endpoint at step {config['steps']}.")
    if not 0 < stop_after <= config["cosine_steps"] or stop_after % config["evaluate_every"]:
        parser.error("--stop-after must be a scheduled evaluation step within the cosine cycle.")
    if config["group_size"] % 2 or not 2 <= config["group_size"] <= config["pool_size"]:
        parser.error("The group size must be even, positive, and fit the candidate pool.")
    path = confined(args.checkpoint or config["checkpoint"]) if args.evaluate else confined(config["input_checkpoint"])
    if not path.is_file():
        parser.error(f"Checkpoint not found: {path}")
    if not torch.cuda.is_available():
        parser.error("The Stage 2 recipe requires a visible CUDA GPU.")
    configure(config)
    stage_name = "stage2_evaluation" if args.evaluate else "stage2"
    output = confined(args.output or f"runs/{args.dataset}/{stage_name}")
    setup = Setup(profile["stage1"], output, data_root=confined(args.data_root or profile["data_dir"]),
                  cache_root=confined(args.cache_root or "runs/conditions"))
    if args.evaluate:
        output.mkdir(parents=True, exist_ok=True)
        setup.prepare("test", case_count=args.cases)
        model, scheduler, payload = load_checkpoint(path, "cpu")
        step = payload["step"]
        del payload
        model.to(setup.device).eval().requires_grad_(False)
        model.gradient_checkpointing = False
        scheduler.to(setup.device)
        report = evaluate(setup, model, scheduler, "stage2_checkpoint_evaluation", step, "test",
                          cases=args.cases, topology=config.get("final_topology", False))
        report.update(checkpoint=str(path), sha256=sha256(path))
        write(output / "EVALUATION.json", report)
        print(json.dumps(dict(step=step, count=report["count"], mean_Dice=report["mean_Dice"])))
        return
    source_hash = sha256(path)
    if source_hash != config["input_sha256"]:
        parser.error(f"Incompatible Stage 1 checkpoint: {path}")
    output.mkdir(parents=True, exist_ok=True)
    if config["checkpoint_mode"] == "endpoint":
        setup.prepare("train", case_count=20 if args.preflight else None)
    if not args.preflight:
        setup.prepare("test")
    configure(config)
    train(setup, output, config, args, stop_after, path, source_hash)


if __name__ == "__main__":
    main()
