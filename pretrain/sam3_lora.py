"""Unified SAM3 LoRA preparation and training for the four dataset recipes."""

from copy import deepcopy
from dataclasses import dataclass
import itertools
import json
import math
import os
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .common import append_json, package_path, sha256, split_paths, starts, training_output, write_json
from .prepare_lora_coco import EXTENSIONS, matching_mask, write_split


@dataclass(frozen=True)
class LoRAProtocol:
    sampling: str
    selection: str
    window: int
    stride: int
    prompt: str
    train_images: int
    test_images: int

    @classmethod
    def from_config(cls, config):
        settings = config['protocol']
        protocol = cls(**{name: settings[name] for name in cls.__dataclass_fields__})
        allowed = {
            'fixed_grid': {'test_dice'},
            'rotating_grid': {'last_epoch'},
            'native_coco': {'validation_loss'},
        }
        if protocol.selection not in allowed.get(protocol.sampling, ()):
            raise ValueError(f'Unsupported LoRA sampling/selection: {protocol.sampling}/{protocol.selection}')
        if min(protocol.window, protocol.stride, protocol.train_images, protocol.test_images) < 1:
            raise ValueError('LoRA protocol requires positive sizes and dataset counts')
        return protocol

    @property
    def native(self):
        return self.sampling == 'native_coco'


def split_files(data_dir, split, expected):
    image_dir, masks = split_paths(data_dir, split)
    paths = sorted(package_path(p) for p in image_dir.iterdir() if p.suffix.lower() in EXTENSIONS)
    if len(paths) != expected:
        raise ValueError(f'Expected {expected} {split} images in {image_dir}, found {len(paths)}')
    for path in paths:
        package_path(matching_mask(masks, path.name))
    return paths, masks


def prepare_coco(protocol, data_dir, output, coco, seed):
    train, labels = split_files(data_dir, 'train', protocol.train_images)
    split_files(data_dir, 'test', protocol.test_images)
    if protocol.native:
        random.Random(seed).shuffle(train)
        count = max(1, round(len(train) * 0.1))
        write_split(coco, 'train', train[count:], labels, protocol.prompt)
        write_split(coco, 'valid', train[:count], labels, protocol.prompt)
    elif protocol.sampling == 'rotating_grid':
        write_split(coco, 'train', train, labels, protocol.prompt, semantic_union=True)
    else:
        images_dir = output / 'windows/train/img'
        labels_dir = output / 'windows/train/lab'
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        windows = []
        size = protocol.window
        for path in train:
            with Image.open(path) as im, Image.open(matching_mask(labels, path.name)) as mask:
                if im.size != mask.size or im.width < size or im.height < size:
                    raise ValueError(f'Misaligned or undersize DRIVE case: {path}')
                rgb = im.convert('RGB')
                gt = mask.convert('L').point(lambda value: 255 if value > 127 else 0)
                for y, x in itertools.product(starts(im.height, size, protocol.stride),
                                              starts(im.width, size, protocol.stride)):
                    name = f'{path.stem}_y{y}_x{x}.png'
                    box = (x, y, x + size, y + size)
                    image = images_dir / name
                    rgb.crop(box).save(image)
                    gt.crop(box).save(labels_dir / name)
                    windows.append(image)
        write_split(coco, 'train', sorted(windows), labels_dir, protocol.prompt, semantic_union=True)
    return verify_coco(protocol, coco)


def verify_coco(protocol, coco):
    splits = ('train', 'valid') if protocol.native else ('train',)
    counts = {}
    for split in splits:
        directory = coco / split
        with package_path(directory / '_annotations.coco.json').open() as handle:
            rows = json.load(handle)
        counts[split] = len(rows['images'])
        for image in rows['images']:
            if not package_path(directory / image['file_name']).is_file():
                raise FileNotFoundError(f'Missing image in COCO index: {image["file_name"]}')
        if protocol.sampling == 'rotating_grid':
            empties = {row['id'] for row in rows['images']} - {ann['image_id'] for ann in rows['annotations']}
            names = sorted(row['file_name'] for row in rows['images'] if row['id'] in empties)
            if names != ['447_G.png', '448_G.png'] or len(rows['annotations']) != protocol.train_images - 2:
                raise ValueError(f'Unexpected FIVES negative samples: {names}')
        if protocol.sampling == 'fixed_grid' and counts[split] != 4 * protocol.train_images:
            raise ValueError(f'Expected four archived DRIVE windows per case, found {counts[split]} samples')
    expected = protocol.train_images * (4 if protocol.sampling == 'fixed_grid' else 1)
    if sum(counts.values()) != expected:
        raise ValueError(f'Expected {expected} LoRA input examples, found {counts}')
    return counts


def datasets(native, protocol, coco, settings):
    if protocol.sampling == 'rotating_grid':
        class RotatingWindowDataset(native.COCOSegmentDataset):
            epoch = 0

            def __getitem__(self, index):
                self.index = index
                return super().__getitem__(index)

            def _sample_crop_box(self, masks, width, height):
                size, stride = protocol.window, protocol.stride
                coordinates = list(itertools.product(starts(height, size, stride), starts(width, size, stride)))
                y, x = coordinates[(self.index + self.epoch) % len(coordinates)]
                return x, y, x + size, y + size

        train = RotatingWindowDataset(coco, random_crop_size=protocol.window, decode_before_crop=True)
    elif protocol.native:
        train = native.COCOSegmentDataset(coco, random_crop_size=settings.get('random_crop_size', protocol.window),
                                          crop_attempts=settings.get('crop_attempts', 12))
    else:
        train = native.COCOSegmentDataset(coco, mask_interpolation='nearest-exact', lowercase_prompt=False,
                                          decode_before_crop=True)
    valid = native.COCOSegmentDataset(coco, 'valid') if protocol.native else None
    if not protocol.native:
        first = train[0]
        assert first.images[0].data.shape == (3, 1008, 1008)
        assert len(first.images[0].objects) == 1 and first.images[0].objects[0].segment.shape == (1008, 1008)
        assert first.find_queries[0].query_text == protocol.prompt
    return train, valid


@torch.no_grad()
def evaluate_vessels(model, protocol, data_dir, device, topology=False):
    from sam3.infer_sam3_lora_text import SAM3LoRATextInference
    from sam3.train.transforms.basic_for_api import ComposeAPI, NormalizeAPI, RandomResizeAPI, ToTensorAPI

    if topology:
        from skimage.morphology import skeletonize
    was_training = model.training
    model.eval()
    inference = SAM3LoRATextInference.__new__(SAM3LoRATextInference)
    inference.device = device
    inference.model = model
    inference.resolution = 1008
    inference.detection_threshold, inference.nms_iou_threshold = .3, .7
    inference.transform = ComposeAPI(transforms=[
        RandomResizeAPI(sizes=1008, max_size=1008, square=True, consistent_transform=False),
        ToTensorAPI(), NormalizeAPI(mean=[.5] * 3, std=[.5] * 3),
    ])
    paths, labels = split_files(data_dir, 'test', protocol.test_images)
    size, stride = protocol.window, protocol.stride
    rows = []
    for path in paths:
        label = matching_mask(labels, path.name)
        with Image.open(path) as im, Image.open(label) as mask:
            rgb = im.convert('RGB')
            truth = np.asarray(mask.convert('L')) > 127
        if truth.shape != (rgb.height, rgb.width):
            raise ValueError(f'Image and GT are misaligned: {path}, {label}')
        probability = np.zeros(truth.shape, dtype=np.float32)
        counts = np.zeros_like(probability)
        for y, x in itertools.product(starts(rgb.height, size, stride), starts(rgb.width, size, stride)):
            patch = rgb.crop((x, y, x + size, y + size))
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=protocol.sampling == 'rotating_grid'):
                soft = inference._predict_one_with_features(patch, protocol.prompt)['soft_mask']
            if soft.shape != (size, size) or not np.isfinite(soft).all():
                raise ValueError(f'Invalid SAM3 probability for {path} at {(x, y)}: {soft.shape}')
            probability[y:y + size, x:x + size] += soft
            counts[y:y + size, x:x + size] += 1
        pred = probability / counts >= .5
        tp = np.count_nonzero(pred & truth)
        row = dict(case=path.stem, dice=float((2 * tp + 1e-8) / (pred.sum() + truth.sum() + 1e-8)))
        if topology:
            ps, ts = skeletonize(pred), skeletonize(truth)
            precision = (ps & truth).sum() / (ps.sum() + 1e-8)
            recall = (ts & pred).sum() / (ts.sum() + 1e-8)
            row['cldice'] = float(2 * precision * recall / (precision + recall + 1e-8))
        rows.append(row)
    model.train(was_training)
    return dict(mean_Dice=float(np.mean([row['dice'] for row in rows])), rows=rows, TEST_cases=len(rows),
                window=size, stride=stride, threshold=.5, TTA=False, prompt=protocol.prompt,
                overlap_merge='mean_probability', selection_uses_TEST=protocol.selection == 'test_dice')


def save_adapter(model, path):
    from sam3.lora_layers import save_lora_weights

    temp = path.with_suffix(path.suffix + '.tmp')
    save_lora_weights(model, str(temp))
    temp.replace(path)


def preflight(native, trainer, train, protocol, settings, output):
    batch_size = settings['batch_size']
    indices = list(range(batch_size))
    # The four updates are diagnostics on a separate fresh model, independent of training.
    rows = []
    for step in range(4):
        if protocol.sampling == 'fixed_grid':
            indices = range(step, step + batch_size)
        elif protocol.sampling == 'rotating_grid' and step == 3:
            indices = [0, 1, 384, 385]
        target = native.collate([train[index] for index in indices])['input']
        batch = native.move_to_device(target, trainer.device, non_blocking=True)
        trainer.optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=settings.get('precision') == 'bf16'):
            loss = native.matching_loss(trainer, batch)
        loss.backward()
        parameters = [p for p in trainer.model.parameters() if p.requires_grad]
        norm = torch.nn.utils.clip_grad_norm_(parameters, settings.get('max_grad_norm') or math.inf)
        if not (torch.isfinite(loss) and torch.isfinite(norm) and norm > 0):
            raise ValueError(f'Invalid preflight loss/gradient at step {step + 1}')
        trainer.optimizer.step()
        rows.append(dict(step=step + 1, loss=float(loss.detach()), preclip_gradient_norm=float(norm)))
    write_json(output / 'PREFLIGHT.json', dict(status='passed', updates_discarded=True, rows=rows,
                                               physical_batch=batch_size, TRAIN_access_only=True))


def run_lora(config, data_dir, output_dir, *, mode='train', coco_dir=None):
    config = deepcopy(config)
    protocol = LoRAProtocol.from_config(config)
    settings = config['training']
    data_dir, output = package_path(data_dir), training_output(output_dir)
    coco = package_path(coco_dir) if coco_dir else output / 'coco'
    config['model']['checkpoint_path'] = str(package_path(config['model']['checkpoint_path']))
    settings['data_dir'] = str(coco)
    config.setdefault('output', {})['output_dir'] = str(output)
    seed = int(settings.get('seed', 1))
    if mode == 'prepare' or not (coco / 'train/_annotations.coco.json').is_file():
        if coco_dir and mode != 'prepare':
            raise FileNotFoundError(f'Custom COCO directory lacks train annotations: {coco}')
        counts = prepare_coco(protocol, data_dir, output, coco, seed)
    else:
        counts = verify_coco(protocol, coco)
    write_json(output / 'DATA_READY.json', dict(counts=counts, prompt=protocol.prompt, window=protocol.window,
                                                stride=protocol.stride, sampling=protocol.sampling, internal_size=1008))
    if mode == 'prepare':
        return 0
    if mode not in {'preflight', 'train'}:
        raise ValueError(f'Unknown LoRA mode: {mode}')
    if not torch.cuda.is_available():
        raise RuntimeError('SAM3 LoRA requires a visible CUDA GPU')
    if mode == 'train' and (output / 'training_history.jsonl').is_file():
        raise FileExistsError(f'Training history already exists in {output}')

    for name, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                        'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                        'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}.items():
        os.environ.setdefault(name, value)
    from sam3 import lora_training as native

    def build():
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if protocol.native:
            torch.cuda.manual_seed_all(seed)
        trainer = native.SAM3Trainer(config, torch.device('cuda'))
        train, valid = datasets(native, protocol, coco, settings)
        return trainer, train, valid

    if not protocol.native:
        torch.set_num_threads(4)
    if protocol.sampling == 'fixed_grid':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if mode == 'preflight' or (not protocol.native and not (output / 'PREFLIGHT.json').is_file()):
        trainer, train, _ = build()
        preflight(native, trainer, train, protocol, settings, output)
        del trainer, train
        if mode == 'preflight':
            return 0
    trainer, train, valid = build()
    checkpoint_hash = sha256(config['model']['checkpoint_path'])
    if checkpoint_hash != '9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e':
        raise ValueError('The packaged SAM3 base checkpoint does not match the archived initialization')
    trainable = {name: p for name, p in trainer.model.named_parameters() if p.requires_grad}
    parameters = list(trainable.values())
    assert all('.lora.' in name for name in trainable)
    assert len(parameters) == 916 and sum(p.numel() for p in parameters) == 18_497_664
    assert all(torch.count_nonzero(p).item() == 0 for name, p in trainable.items() if name.endswith('lora_B'))
    write_json(output / 'MODEL_AUDIT.json', dict(base_checkpoint_SHA256=checkpoint_hash, trainable_tensors=len(parameters),
                                                trainable_parameters=sum(p.numel() for p in parameters)))

    validation = None
    loader_args = dict(batch_size=settings['batch_size'], num_workers=settings.get('num_workers', 0),
                       pin_memory=True, collate_fn=native.collate)
    if valid is not None:
        validation = DataLoader(valid, shuffle=False, **loader_args)
    rotating = protocol.sampling == 'rotating_grid'
    loader = None
    if not rotating:
        generator = None if protocol.native else torch.Generator().manual_seed(seed)
        persistent_workers = not protocol.native and loader_args['num_workers'] > 0
        loader = DataLoader(train, shuffle=True, generator=generator, persistent_workers=persistent_workers,
                            **loader_args)
    if protocol.selection == 'test_dice':
        baseline = evaluate_vessels(trainer.model, protocol, data_dir, trainer.device)
        write_json(output / 'baseline_TEST20.json', baseline)
    epochs = int(settings['num_epochs'])
    total = epochs * math.ceil(len(train) / settings['batch_size'])
    step = 0
    best = None
    for epoch in range(1, epochs + 1):
        trainer.model.train()
        if rotating:
            train.epoch = epoch - 1
            loader = DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(seed + epoch),
                                persistent_workers=False, **loader_args)
        losses = []
        for row in tqdm(loader, desc=f'SAM3 LoRA epoch {epoch}/{epochs}'):
            step += 1
            lr = float(settings['learning_rate'])
            if settings.get('lr_scheduler') == 'cosine_to_zero' and total > 1:
                lr *= .5 * (1 + math.cos(math.pi * (step - 1) / (total - 1)))
            for group in trainer.optimizer.param_groups:
                group['lr'] = lr
            batch = native.move_to_device(row['input'], trainer.device, non_blocking=not protocol.native)
            if not protocol.native:
                trainer.optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=settings.get('precision') == 'bf16'):
                loss = native.matching_loss(trainer, batch)
            if protocol.native:
                trainer.optimizer.zero_grad()
            if not torch.isfinite(loss):
                raise ValueError(f'Non-finite LoRA loss at step {step}')
            loss.backward()
            clip = settings.get('max_grad_norm')
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, clip)) if clip is not None else None
            if norm is not None and not math.isfinite(norm):
                raise ValueError(f'Non-finite LoRA gradient at step {step}')
            trainer.optimizer.step()
            if not protocol.native:
                trainer.optimizer.zero_grad(set_to_none=True)
            value = float(loss.detach())
            losses.append(value)
            append_json(output / 'training_history.jsonl', dict(step=step, epoch=epoch, loss=value, LR=lr,
                                                                 gradient_norm=norm))
            del row, batch, loss
        last_path = output / 'last_lora_weights.pt'
        if rotating:
            save_adapter(trainer.model, output / f'epoch_{epoch:03d}_lora_weights.pt')
            save_adapter(trainer.model, last_path)
            rng_path = output / 'optimizer_and_rng_latest.pt'
            temp = rng_path.with_suffix('.pt.tmp')
            torch.save(dict(step=step, epoch=epoch, optimizer=trainer.optimizer.state_dict(),
                            torch_RNG=torch.get_rng_state(), CUDA_RNG=torch.cuda.get_rng_state_all()), temp)
            temp.replace(rng_path)
        elif validation is not None:
            trainer.model.eval()
            with torch.no_grad():
                valid_losses = [float(native.matching_loss(trainer, native.move_to_device(row['input'], trainer.device)))
                                for row in validation]
            monitor = dict(epoch=epoch, train_loss=float(np.mean(losses)), val_loss=float(np.mean(valid_losses)))
            append_json(output / 'val_stats.json', monitor)
            save_adapter(trainer.model, last_path)
            if best is None or monitor['val_loss'] < best['val_loss']:
                best = monitor
                save_adapter(trainer.model, output / 'best_lora_weights.pt')
            torch.cuda.empty_cache()
        else:
            monitor = evaluate_vessels(trainer.model, protocol, data_dir, trainer.device)
            monitor.update(epoch=epoch, step=step, gain_pp=100 * (monitor['mean_Dice'] - baseline['mean_Dice']))
            append_json(output / 'selection_history.jsonl', monitor)
            if best is None or monitor['mean_Dice'] > best['mean_Dice']:
                best = monitor
                save_adapter(trainer.model, output / 'best_lora_weights.pt')
        print(f'LoRA epoch {epoch}/{epochs}, step {step}/{total}', flush=True)
    if not protocol.native:
        if not rotating:
            save_adapter(trainer.model, last_path)
            state = torch.load(output / 'best_lora_weights.pt', map_location='cpu', weights_only=True)
            trainer.model.load_state_dict(state, strict=False)
        full = evaluate_vessels(trainer.model, protocol, data_dir, trainer.device, topology=True)
        write_json(output / f'final_full{protocol.test_images}_TEST.json', full)
    else:
        full = None
    selected = last_path if rotating else output / 'best_lora_weights.pt'
    baseline_adapter = config['protocol'].get('baseline_adapter', selected.name)
    if baseline_adapter not in {'last_lora_weights.pt', 'best_lora_weights.pt'}:
        raise ValueError(f'Unknown LoRA adapter for the downstream baseline: {baseline_adapter}')
    downstream = output / baseline_adapter
    write_json(output / 'FINAL_RESULTS.json', dict(status='completed', epochs=epochs, steps=step, best=best,
                                                    full_TEST=full, selected_adapter=str(selected),
                                                    selected_SHA256=sha256(selected),
                                                    downstream_adapter=str(downstream),
                                                    downstream_SHA256=sha256(downstream)))
    return 0
