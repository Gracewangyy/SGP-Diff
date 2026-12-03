"""Run SGP-Diff pretraining, Stage 1, or Stage 2 with the selected dataset configuration."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True

from config import CODE, DATASETS, PACKAGE, confined, load


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("stage", choices=("prepare-coco", "sam3_lora", "mask_vae", "stage1", "stage2"))
    parser.add_argument("--config", type=Path, help="Override the selected dataset YAML with a file in configs/.")
    parser.add_argument("--data-root", type=Path, help="Directory inside the repository containing dataset folders.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-root", type=Path, default=PACKAGE / "runs/conditions")
    parser.add_argument("--coco-dir", type=Path)
    parser.add_argument("--cases", type=int)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--prepare", action="store_true", help="Create SAM3 conditions using Stage 1's shared reader.")
    parser.add_argument("--split", choices=("train", "test"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight", "--preflight-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    modes = (args.evaluate, args.prepare, args.resume, args.preflight, args.self_test)
    if sum(modes) > 1:
        parser.error("Select one of evaluate, prepare, resume, preflight, or self-test.")
    if args.checkpoint and not args.evaluate:
        parser.error("--checkpoint requires --evaluate.")
    if args.cases is not None and (not args.evaluate or args.stage not in ("stage1", "stage2") or args.cases < 1):
        parser.error("--cases requires Stage 1 or Stage 2 evaluation and a positive count.")
    if args.stop_after is not None and (args.stage not in ("stage1", "stage2") or any(modes) and not args.resume):
        parser.error("--stop-after applies to Stage 1 or Stage 2 training.")
    if args.coco_dir and args.stage not in ("prepare-coco", "sam3_lora"):
        parser.error("--coco-dir applies to SAM3 LoRA.")
    if args.prepare and args.stage != "stage1" or args.split and not args.prepare:
        parser.error("--prepare [--split train|test] applies to Stage 1.")
    if args.evaluate and args.stage not in ("mask_vae", "stage1", "stage2"):
        parser.error("Evaluate a Mask VAE, Stage 1 or Stage 2 checkpoint.")
    if args.self_test and args.stage != "stage2":
        parser.error("--self-test applies to Stage 2.")
    if args.resume and args.stage not in ("stage1", "stage2"):
        parser.error("--resume applies to Stage 1 or Stage 2.")
    return parser, args


def main():
    parser, args = parse_args()
    try:
        location, profile = load(args.dataset, args.config)
        data_dir = confined(profile["data_dir"])
        if args.data_root:
            data_dir = confined(confined(args.data_root) / data_dir.name)
        if not (args.dry_run or args.self_test) and not data_dir.is_dir():
            parser.error(f"Dataset directory is missing: {data_dir}")
        stage = "sam3_lora" if args.stage == "prepare-coco" else args.stage
        output_name = f"{stage}_evaluation" if args.evaluate else stage
        output = confined(args.output or PACKAGE / "runs" / args.dataset / output_name)
        cache = confined(args.cache_root)
        checkpoint = confined(args.checkpoint) if args.checkpoint else None
        coco = confined(args.coco_dir) if args.coco_dir else None
    except ValueError as error:
        parser.error(str(error))
    weights = confined("weights")
    protected = tuple(PACKAGE / name for name in ("weights", "data", "configs", "dit", "pretrain", "sam3", "stage1", "stage2"))
    for path in (output, cache, coco):
        if path is not None and (path == PACKAGE or any(path.is_relative_to(directory) for directory in protected)):
            parser.error("Output, COCO and cache paths must be outside source, data, and weights directories. Use runs/.")
    settings = profile["pretrain"][stage] if stage in ("sam3_lora", "mask_vae") else profile[stage]
    if args.evaluate and args.checkpoint is None:
        record = settings["evaluate"] if stage == "stage1" else settings
        if record.get("checkpoint"):
            checkpoint = confined(record["checkpoint"])
    if not (args.dry_run or args.self_test) and checkpoint and not checkpoint.is_file():
        parser.error(f"Checkpoint is missing: {checkpoint}")

    if args.stage == "mask_vae" and args.evaluate and settings["train"]["selection"] != "fixed_train_reconstruction":
        parser.error("This dataset has no fixed VAE reconstruction evaluation cohort.")
    if args.dry_run:
        print(json.dumps(dict(dataset=args.dataset, stage=args.stage, config=str(location),
                              data_dir=str(data_dir), weights_dir=str(weights), output_dir=str(output),
                              condition_cache=str(cache / args.dataset), checkpoint=str(checkpoint) if checkpoint else None,
                              settings=settings), indent=2))
        return 0

    environment = dict(os.environ, MPLCONFIGDIR=str(confined("runs/.matplotlib")),
                       PYTHONPYCACHEPREFIX=str(confined("runs/.pycache")),
                       PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    environment.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if stage in ("stage1", "stage2"):
        command = [sys.executable, "-B", "-m", f"{stage}.train", args.dataset, "--config", str(location),
                   "--output", str(output), "--cache-root", str(cache), "--data-root", str(data_dir)]
        for active, flag in ((args.evaluate, "--evaluate"), (args.prepare, "--prepare"), (args.resume, "--resume"),
                             (args.preflight, "--preflight"), (args.self_test, "--self-test")):
            if active:
                command.append(flag)
        for value, flag in ((args.split, "--split"), (args.cases, "--cases"), (args.stop_after, "--stop-after"),
                            (checkpoint, "--checkpoint")):
            if value is not None:
                command.extend((flag, str(value)))
        return subprocess.call(command, cwd=CODE, env=environment)

    os.environ.update({key: environment[key] for key in ("MPLCONFIGDIR", "PYTHONDONTWRITEBYTECODE",
                                                        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                                                        "CUBLAS_WORKSPACE_CONFIG")})
    sys.dont_write_bytecode = True
    mode = "prepare" if args.stage == "prepare-coco" else "preflight" if args.preflight else "train"
    if stage == "sam3_lora":
        from pretrain.sam3_lora import run_lora
        run_lora(settings, data_dir, output, mode=mode, coco_dir=coco)
    else:
        from pretrain.mask_vae import run_vae
        run_vae(settings, data_dir, output, mode=mode, evaluate=args.evaluate, checkpoint=checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
