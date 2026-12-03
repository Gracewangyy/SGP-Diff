"""Shared native-window data, SAM3 conditioning, and segmentation evaluation."""

from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import random
from threading import Lock
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from config import PACKAGE, confined as internal_path

from segmentation_metrics import binary_metrics, hard_dice, mask_probability, skeleton_dice, topology_metrics

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def window_starts(length, window, stride):
    if not 0 < stride <= window <= length:
        raise ValueError("Window and stride must cover the native image.")
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


def autocast(device, precision):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda" and precision == "bf16")


@contextmanager
def preserve_rng():
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class Split:
    """A native image split with a fixed row-major window order."""

    def __init__(self, setup, name):
        self.setup, self.split = setup, name
        geometry = setup.geometry
        directory = setup.data_root / name
        image_dir = internal_path(directory / geometry.get("image_dir", "img"))
        label_dir = internal_path(directory / geometry.get("label_dir", "lab"))
        self.images = self.index_images(image_dir, geometry.get("image_extensions", IMAGE_EXTENSIONS))
        self.labels = self.index_images(label_dir)
        self.names = sorted(self.images)
        count = geometry[f"{name}_count"]
        if len(self.names) != count or set(self.images) != set(self.labels):
            raise ValueError(f"Expected {count} image/label pairs in {directory}.")
        self.coordinates = [(y, x) for y in setup.ys for x in setup.xs]
        self.keys = [(case, y, x) for case in self.names for y, x in self.coordinates]

    @staticmethod
    def index_images(directory, extensions=IMAGE_EXTENSIONS):
        return {p.stem: p for p in sorted(directory.iterdir())
                if p.suffix.lower() in extensions and p.is_file()}

    @lru_cache(maxsize=4)
    def native(self, case):
        grayscale = self.setup.geometry.get("grayscale", False)
        with Image.open(internal_path(self.images[case])) as source:
            image = np.asarray(source.convert("L" if grayscale else "RGB")).copy()
        with Image.open(internal_path(self.labels[case])) as source:
            label = np.asarray(source.convert("L")).copy()
        if image.shape[:2] != self.setup.shape or label.shape != self.setup.shape:
            raise ValueError(f"Native image and GT dimensions differ from configuration for {case}")
        return image, label

    @lru_cache(maxsize=4)
    def raw(self, case):
        image, label = self.native(case)
        if self.setup.geometry.get("grayscale", False):
            rgb = np.broadcast_to(image, (3, *image.shape)).astype(np.float32)
        else:
            rgb = np.moveaxis(image, -1, 0).astype(np.float32)
        if self.setup.geometry.get("rgb_normalization", "255") == "127.5":
            rgb = rgb / 127.5 - 1.0
        else:
            if self.setup.geometry.get("grayscale", False) or rgb.max() > 1.5:
                rgb /= 255.0
            rgb = rgb * 2.0 - 1.0
        threshold = 127 if label.max() > 1.5 else 0.5
        return rgb, (label > threshold)[None].astype(np.float32)

    def load_cpu(self, key):
        case, y, x = key
        window = self.setup.window
        image, target = self.raw(case)
        proposal, feature = self.setup.conditions.get(self, key)
        return (
            torch.from_numpy(image[:, y:y+window, x:x+window].copy()),
            proposal,
            feature,
            torch.from_numpy(target[:, y:y+window, x:x+window].copy()),
        )

    def batch(self, keys):
        if isinstance(keys, torch.Tensor):
            keys = keys.tolist()
        samples = [self.load_cpu(self.keys[key] if isinstance(key, (int, np.integer)) else tuple(key))
                   for key in keys]
        return tuple(torch.stack(column).to(self.setup.device) for column in zip(*samples))


class Conditions:
    def __init__(self, setup):
        self.setup = setup
        self.settings = setup.config["teacher"]
        self.teacher = None
        self.lock = Lock()
        self.resident = OrderedDict()
        self.train_files = OrderedDict()
        self.cache_limit = self.settings.get("train_cache_limit_bytes")
        if self.cache_limit:
            paths = sorted((setup.cache_dir / "train").glob("*.pt"), key=lambda p: p.stat().st_mtime)
            self.train_files.update((internal_path(p), p.stat().st_size) for p in paths)
        self.train_bytes = sum(self.train_files.values())
        self.adapter = internal_path(self.settings["adapter"])
        self.base = internal_path(self.settings.get("base", "weights/shared/sam3/base_sam3.pt"))
        self.identity = dict(
            adapter_sha256=self.settings.get("adapter_sha256") or sha256(self.adapter),
            base_sha256=self.settings.get("base_sha256") or sha256(self.base),
            prompt=self.settings["prompt"], resolution=self.settings.get("resolution", 1008),
            threshold=self.settings["detection_threshold"], nms_iou=self.settings["nms_iou"],
            window=setup.window, dtype=self.settings.get("cache_dtype", "float32"),
            preprocess=self.settings.get("preprocess", "pil"),
            tf32=self.settings.get("tf32"),
        )

    def get_teacher(self):
        if self.teacher is None:
            if self.setup.device.type != "cuda":
                raise RuntimeError("Generating SAM3 conditions requires CUDA.")
            from sam3.teacher import OnlineSam3Teacher

            for path, key in ((self.base, "base_sha256"), (self.adapter, "adapter_sha256")):
                if sha256(path) != self.identity[key]:
                    raise ValueError(f"SHA-256 mismatch for {path}")
            args = SimpleNamespace(
                sam3_checkpoint=str(self.base), sam3_lora_weights=str(self.adapter),
                sam3_lora_config={"lora": self.settings["lora"]},
                sam3_resolution=self.identity["resolution"], sam3_prompt=self.identity["prompt"],
                sam3_threshold=self.identity["threshold"], sam3_nms_iou=self.identity["nms_iou"],
                online_teacher_batch_size=1, image_size=self.setup.window,
            )
            self.teacher = OnlineSam3Teacher(args, self.setup.device)
            self.teacher.inferencer.model.eval().requires_grad_(False)
        return self.teacher

    @torch.no_grad()
    def fresh(self, split, key):
        case, y, x = key
        window = self.setup.window
        preserve = preserve_rng() if self.settings.get("preserve_rng", False) else nullcontext()
        tf32 = self.settings.get("tf32")
        original_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        if tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = tf32
            torch.backends.cudnn.allow_tf32 = tf32
        try:
            with preserve:
                proposal, feature = self.compute(split, case, y, x, window)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = original_tf32
        dtype = {"float32": torch.float32, "float16": torch.float16}[self.identity["dtype"]]
        proposal, feature = (item.detach().to(device="cpu", dtype=dtype).contiguous()
                             for item in (proposal, feature))
        return {"metadata": self.identity, "key": list(key), "split": split.split,
                "proposal": proposal, "feature": feature}

    def compute(self, split, case, y, x, window):
        teacher = self.get_teacher()
        if self.identity["preprocess"] == "normalized_tensor":
            rgb, _ = split.raw(case)
            value = teacher(torch.from_numpy(rgb[:, y:y+window, x:x+window].copy())[None])
            proposal = value["proposal_native"][0]
            feature = value["teacher_feature"][0]
        else:
            rgb, _ = split.native(case)
            crop = Image.fromarray(rgb[y:y+window, x:x+window].copy()).convert("RGB")
            result = teacher.inferencer.predict_pil_batch_with_features([crop], self.identity["prompt"])[0]
            proposal = torch.as_tensor(result["soft_mask"]).float()
            if proposal.ndim == 3:
                proposal = proposal[..., 0]
            proposal = F.interpolate(proposal[None,None], size=(window, window), mode="bilinear",
                                     align_corners=False)[0]
            feature = result["vision_features"]
        return proposal, feature

    def get(self, split, key):
        name = (split.split, *key)
        with self.lock:
            if name in self.resident:
                self.resident.move_to_end(name)
                return self.resident[name]
            case, y, x = key
            path = internal_path(self.setup.cache_dir / split.split / f"{case}_y{y}_x{x}.pt")
            if path.is_file():
                item = torch.load(path, map_location="cpu", weights_only=True)
                if path in self.train_files:
                    self.train_files.move_to_end(path)
            else:
                item = self.fresh(split, key)
                path.parent.mkdir(parents=True, exist_ok=True)
                if split.split == "train" and self.cache_limit:
                    size = sum(item[k].numel()*item[k].element_size() for k in ("proposal", "feature"))
                    while self.train_files and self.train_bytes + size > self.cache_limit:
                        victim, amount = self.train_files.popitem(last=False)
                        victim.unlink(missing_ok=True)
                        self.train_bytes -= amount
                temporary = path.with_suffix(f".{os.getpid()}.tmp")
                torch.save(item, temporary)
                temporary.replace(path)
                if split.split == "train" and self.cache_limit:
                    self.train_files[path] = path.stat().st_size
                    self.train_bytes += self.train_files[path]
            if item.get("metadata") != self.identity or item.get("split") != split.split or item.get("key") != list(key):
                raise ValueError(f"Condition metadata mismatch in {path}. Choose a fresh cache root.")
            proposal, feature = item["proposal"].float(), item["feature"].float()
            if proposal.shape != (1, self.setup.window, self.setup.window) or feature.shape != (256, 72, 72):
                raise ValueError(f"Unexpected SAM3 condition shape in {path}.")
            self.resident[name] = (proposal, feature)
            if len(self.resident) > 8:
                self.resident.popitem(last=False)
            return self.resident[name]

    def release(self):
        self.teacher = None
        self.resident.clear()
        if self.setup.device.type == "cuda":
            torch.cuda.empty_cache()


class Setup:
    def __init__(self, config, output, *, data_root=None, cache_root=None, device="cuda"):
        self.config = config
        self.geometry = config["dataset"]
        self.dataset = self.geometry["name"]
        self.shape = tuple(self.geometry["shape"])
        self.window = self.geometry["window"]
        self.ys = window_starts(self.shape[0], self.window, self.geometry["stride"])
        self.xs = window_starts(self.shape[1], self.window, self.geometry["stride"])
        self.data_root = internal_path(data_root or f"data/{self.geometry.get('directory', self.dataset)}")
        self.output = internal_path(output)
        self.cache_dir = internal_path(Path(cache_root or PACKAGE / "runs/conditions") / self.dataset)
        weights = PACKAGE / "weights"
        if any(path.is_relative_to(weights) for path in (self.output, self.cache_dir)):
            raise ValueError("Run outputs and conditions must be outside the archived weights directory.")
        self.device = torch.device(device)
        self.conditions = Conditions(self)

    def configure(self):
        train = self.config["train"]
        seed = train.get("seed", 1)
        torch.set_num_threads(train.get("cpu_threads", 4))
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = train.get("cudnn_deterministic", False)
        tf32 = train.get("tf32")
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
        torch.backends.cudnn.allow_tf32 = True if tf32 is None else bool(tf32)

    def data(self, split):
        return Split(self, split)

    def prepare(self, split, case_count=None):
        data = self.data(split)
        names = data.names[:case_count]
        for case_index, case in enumerate(names, 1):
            for y, x in data.coordinates:
                self.conditions.get(data, (case, y, x))
            if case_index % 20 == 0 or case_index == len(names):
                print(f"{self.dataset} SAM3 {split} {case_index}/{len(names)}", flush=True)
        self.conditions.release()

    @torch.no_grad()
    def evaluate(self, model, scheduler, split, step, noise_scale=0, case_count=None, topology=False):
        data = self.data(split) if isinstance(split, str) else split
        settings = self.config["evaluate"]
        train = self.config["train"]
        batch = settings.get("batch_size", 1)
        threshold = settings.get("threshold", 0.5)
        gpu_merge = settings.get("metric") == "torch"
        merge_device = self.device if gpu_merge else torch.device("cpu")
        old_mode = model.training
        model.eval()
        rows = []
        try:
            with preserve_rng():
                for case_index, case in enumerate(data.names[:case_count]):
                    combined = torch.zeros((1, *self.shape), device=merge_device)
                    coverage = torch.zeros_like(combined)
                    for start in range(0, len(data.coordinates), batch):
                        coords = data.coordinates[start:start+batch]
                        image, proposal, feature, _ = data.batch([(case, y, x) for y, x in coords])
                        t_add = torch.full((len(coords),), train.get("t_add", 250),
                                           dtype=torch.long, device=self.device)
                        t_diff = torch.full_like(t_add, train.get("t_diff", 100))
                        generator = None
                        noise = None
                        if noise_scale:
                            y, x = coords[0]
                            base_seed = settings.get("noise_seed", train.get("seed", 1))
                            offset = y * 17 + x if batch == 1 else start
                            generator = torch.Generator(device=self.device).manual_seed(
                                base_seed + case_index * 100_003 + offset)
                        elif gpu_merge:
                            noise = image.new_zeros((len(coords), model.latent_channels, *model.latent_shape))
                        with autocast(self.device, settings.get("precision", train.get("precision", "bf16"))):
                            result = scheduler.one_step(model, image, proposal, feature, t_add, t_diff,
                                noise=noise, noise_scale=noise_scale, generator=generator, deterministic_latent=True)
                            probability = mask_probability(result["mask_logit"])
                            if settings.get("resize_same_shape", False):
                                probability = F.interpolate(probability, size=(self.window, self.window),
                                                            mode="bilinear", align_corners=False)
                        for value, (y, x) in zip(probability.float().to(merge_device), coords, strict=True):
                            combined[:, y:y+self.window, x:x+self.window] += value
                            coverage[:, y:y+self.window, x:x+self.window] += 1
                    probability = combined / coverage
                    target = data.raw(case)[1]
                    prediction = (probability[0].cpu().numpy() >= threshold)
                    truth = target[0] > 0.5
                    dice, precision, recall, jaccard = binary_metrics(prediction, truth)
                    if gpu_merge:
                        dice = float(hard_dice(probability[None], torch.from_numpy(target)[None].to(merge_device),
                                               threshold=threshold).item())
                    row = dict(case=case, dice=dice, precision=precision, recall=recall, jaccard=jaccard)
                    if topology and settings.get("topology_mode") == "skeleton":
                        row["cldice"] = skeleton_dice(prediction, truth)
                    elif topology:
                        row.update(topology_metrics(prediction, truth))
                    rows.append(row)
                    if len(rows) % 20 == 0 or len(rows) == len(data.names[:case_count]):
                        print(f"{self.dataset} TEST step {step}: {len(rows)}/{len(data.names[:case_count])}", flush=True)
        finally:
            model.train(old_mode)
        metrics = {k: float(np.mean([row[k] for row in rows])) for k in rows[0] if k != "case"}
        return dict(step=step, mean_Dice=metrics["dice"], count=len(rows), noise=noise_scale,
                    per_image=rows, metrics=metrics, topology=topology)
