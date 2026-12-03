"""Verify four datasets against the one shared model and the weight index."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


from config import DATASETS, PACKAGE, confined, load
from dit.checkpoint import STAGE_NAME
from dit.correction import SGPDiffCorrectionDiT
from dit.scheduler import DiffusionScheduler
from mask_vae_model import MaskDecoder, MaskVAEEncoder


STAGE2_TRAINABLE_MODULES = {
    "blocks",
    "epsilon_head",
    "mlp",
    "norm",
    "sam3_projection",
    "skip",
    "t_embedder",
    "x_embedder",
}


def load_verified(weights, entry):
    checkpoint = (weights / entry["path"]).resolve()
    if not checkpoint.is_relative_to(weights):
        raise ValueError(f"Checkpoint path outside the weight directory: {checkpoint}")
    if checkpoint.stat().st_size != entry["size"]:
        raise ValueError(f"Unexpected size: {checkpoint}")
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if "step" in entry and payload.get("step") != entry["step"]:
        raise ValueError(f"Checkpoint step differs from the index: {checkpoint}")
    return payload


def tensor_schema(state):
    return {key: (tuple(tensor.shape), tensor.dtype) for key, tensor in state.items()}


def verify_lora(adapter, detector, rank):
    """Match each adapter pair to its SAM3 linear or fused Q/K/V weight."""
    suffix = ".lora.lora_A"
    targets = [key.removesuffix(suffix) for key in adapter if key.endswith(suffix)]
    if not targets or len(adapter) != 2 * len(targets):
        raise ValueError("Expected one LoRA A/B pair per target")
    for target in targets:
        a = adapter[target + suffix]
        b = adapter[target + ".lora.lora_B"]
        weight = detector.get(target + ".weight")
        if weight is None:
            layer, projection = target.rsplit(".", 1)
            if projection not in {"q_proj", "k_proj", "v_proj"}:
                raise ValueError(f"LoRA target missing from SAM3: {target}")
            weight = detector.get(layer + ".in_proj_weight")
            if weight is None or weight.shape[0] % 3:
                raise ValueError(f"Invalid fused attention weight for {target}")
            out_features, in_features = weight.shape[0] // 3, weight.shape[1]
        else:
            out_features, in_features = weight.shape
        # This SAM3 LoRA implementation stores A as [in, rank] and B as [rank, out].
        if a.shape != (in_features, rank) or b.shape != (rank, out_features):
            raise ValueError(f"LoRA rank or projection shape mismatch: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=PACKAGE / "weights")
    arguments = parser.parse_args()
    weights = confined(arguments.weights)
    index = json.loads((weights / "INDEX.json").read_text())
    profiles = {dataset: load(dataset)[1] for dataset in DATASETS}

    base = load_verified(weights, index["shared"]["sam3"])
    detector = {
        key.removeprefix("detector."): tensor
        for key, tensor in base.get("model", base).items()
        if key.startswith("detector.")
    }
    if not detector:
        raise ValueError("The SAM3 checkpoint is missing detector weights")
    report = {"sam3_detector_tensors": len(detector), "datasets": {}}
    shared_dit = None
    shared_adapter = None
    expected = {index["shared"]["sam3"]["path"]}
    for dataset, profile in profiles.items():
        rank = profile["pretrain"]["sam3_lora"]["lora"]["rank"]
        entries = index["datasets"][dataset]
        configured_files = {
            "sam3_lora": profile["stage1"]["teacher"]["adapter"],
            "mask_vae": profile["stage1"]["train"]["vae_checkpoint"],
            "stage1": profile["stage1"]["evaluate"]["checkpoint"],
            "stage2": profile["stage2"]["checkpoint"],
        }
        for stage, file in configured_files.items():
            if confined(file) != (PACKAGE / "weights" / entries[stage]["path"]).resolve():
                raise ValueError(f"{dataset} {stage}: checkpoint resolves differently in configuration and index")
        expected.update(entry["path"] for entry in entries.values())
        adapter = load_verified(weights, entries["sam3_lora"])
        verify_lora(adapter, detector, rank)
        adapter_schema = tensor_schema(adapter)
        if shared_adapter is not None and adapter_schema != shared_adapter:
            raise ValueError(f"{dataset}: LoRA schema differs from the shared architecture")
        shared_adapter = adapter_schema

        mask = load_verified(weights, entries["mask_vae"])
        if mask.get("stage") != "mask_vae_pretrain":
            raise ValueError(f"{dataset}: unexpected VAE checkpoint type")
        base_channels, latent_channels = mask["vae_base_channels"], mask["latent_channels"]
        MaskVAEEncoder(base_channels, latent_channels).load_state_dict(
            mask["encoder_state"], strict=True
        )
        MaskDecoder(latent_channels, base_channels).load_state_dict(
            mask["decoder_state"], strict=True
        )
        checks = {
            "sam3_lora_tensors": len(adapter),
            "mask_vae_step": mask["step"],
            "mask_vae_image_size": mask["image_size"],
        }
        stage1_config = profile["stage1"]["model"]
        stage1_state = None
        for stage in ("stage1", "stage2"):
            checkpoint = load_verified(weights, entries[stage])
            if checkpoint.get("stage") != STAGE_NAME:
                raise ValueError(f"{dataset} {stage}: unexpected checkpoint type")
            model_config = checkpoint["model_config"]
            scheduler_config = checkpoint["scheduler_config"]
            for key, value in model_config.items():
                if key in stage1_config and value != stage1_config[key]:
                    raise ValueError(f"{dataset} {stage}: {key} differs from the Stage 1 configuration")
            with torch.device("meta"):
                model = SGPDiffCorrectionDiT(**model_config)
            model.load_state_dict(checkpoint["model_state"], strict=True, assign=True)
            DiffusionScheduler(**scheduler_config)
            architecture = (model.config_dict(), scheduler_config, tensor_schema(model.state_dict()))
            if shared_dit is not None:
                shared_config, shared_schedule, shared_schema = shared_dit
                common_fields = (key for key in shared_config if key != "image_size")
                if (scheduler_config != shared_schedule or architecture[2] != shared_schema
                        or any(architecture[0].get(key) != shared_config[key] for key in common_fields)):
                    raise ValueError(f"{dataset} {stage}: DiT architecture or schedule differs")
            if shared_dit is None:
                shared_dit = architecture

            for module, state_key in (("mask_encoder", "encoder_state"), ("mask_decoder", "decoder_state")):
                saved = getattr(model, module).state_dict()
                original = mask[state_key]
                if saved.keys() != original.keys() or not all(
                    torch.equal(saved[key], original[key]) for key in saved
                ):
                    raise ValueError(f"{dataset} {stage}: {module} differs from archived VAE")
            checks[stage] = {"step": checkpoint["step"], "tensors": len(model.state_dict()),
                             "image_size": model_config["image_size"]}
            if stage == "stage1":
                stage1_state = checkpoint["model_state"]
            else:
                training = checkpoint["training_config"]
                reference_sha = training.get("reference_sha256", training.get("stage1_sha256"))
                if reference_sha != entries["stage1"]["sha256"]:
                    raise ValueError(f"{dataset}: Stage 2 points to a different Stage 1 checkpoint")
                noise = training.get("first_noise_range", [
                    training.get("candidate_noise_scale_min"), training.get("candidate_noise_scale_max"),
                ])
                kl = training.get("reference_kl", training.get("reference_kl_weight"))
                omega = training.get("omega", training.get("epsilon_gdpo_omega"))
                recipe = profile["stage2"]
                scale = recipe["first_noise_scale"]
                if (training["seed"], noise, kl, omega, training["learning_rate"]) != (
                    recipe["seed"], [scale, scale], recipe["kl_weight"], recipe["omega"], recipe["learning_rate"],
                ):
                    raise ValueError(f"{dataset}: Stage 2 training settings differ from baseline")
                checks[stage]["references_archived_stage1"] = True
                changed = [
                    key for key, value in checkpoint["model_state"].items()
                    if not torch.equal(value, stage1_state[key])
                ]
                modules = {key.split(".", 1)[0] for key in changed}
                if not changed or not modules <= STAGE2_TRAINABLE_MODULES:
                    raise ValueError(f"{dataset}: unexpected Stage 2 weight changes {sorted(modules)}")
                checks[stage]["tensors_changed_from_stage1"] = len(changed)
        report["datasets"][dataset] = checks

    files = {str(path.relative_to(weights)) for path in weights.rglob("*.pt")}
    if files != expected:
        raise ValueError(f"Weight index discrepancy: missing={sorted(expected - files)}, unindexed={sorted(files - expected)}")
    report["files_verified"] = len(expected)
    report["dit_config"], report["scheduler_config"], _ = shared_dit
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
