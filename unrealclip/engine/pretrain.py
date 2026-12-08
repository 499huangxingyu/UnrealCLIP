"""UnrealCLIP pretraining with VAG-, PU-Supervision and Adaptive Sampler."""

from __future__ import annotations

import json
import os
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer

from ..data import CCTAPretrainingDataset, UnrealCLIPCollator
from ..models import (
    AdaptiveSampler,
    PUSupervision,
    UnrealCLIP,
    UnrealCLIPConfig,
    UnrealitySemanticBase,
)
from ..utils import (
    barrier,
    init_distributed,
    is_main_process,
    load_checkpoint,
    save_checkpoint,
    setup_seed,
    unwrap,
)
from .common import (
    RunningMeter,
    autocast_context,
    build_optimizer,
    build_scheduler,
    move_to_device,
)


def _seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    import numpy as np
    import random

    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _save(model, sampler, output_dir: str, step: int) -> None:
    if not is_main_process():
        return
    directory = os.path.join(output_dir, f"checkpoint-{step}")
    os.makedirs(directory, exist_ok=True)
    model = unwrap(model)
    save_checkpoint(model, os.path.join(directory, "model.safetensors"))
    model.config.save_json(os.path.join(directory, "config.json"))
    with open(os.path.join(directory, "sampler.json"), "w", encoding="utf-8") as handle:
        json.dump(sampler.state_dict(), handle, indent=2)
    print(f"[save] {directory}", flush=True)


def run(cfg) -> None:
    distributed, rank, world_size, local_rank = init_distributed()
    setup_seed(int(cfg.get("seed", 2024)) + rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    output_dir = cfg.out_dir
    if is_main_process():
        os.makedirs(output_dir, exist_ok=True)
    barrier()

    tokenizer = AutoTokenizer.from_pretrained(cfg.text_model)
    semantic_base = (
        UnrealitySemanticBase.from_json(cfg.modifier_labels_path)
        if cfg.get("modifier_labels_path")
        else UnrealitySemanticBase()
    )
    sampler = AdaptiveSampler(
        num_buckets=int(cfg.get("num_buckets", 5)),
        alpha=float(cfg.get("sampler_alpha", 0.9)),
        temperature=float(cfg.get("sampler_temperature", 1.0)),
        uniform_weight=float(cfg.get("sampler_uniform_weight", 0.3)),
    )
    semantic_base.validate_buckets(sampler)

    init_checkpoint = cfg.get("init_checkpoint")
    model_config = UnrealCLIPConfig(
        text_model=cfg.text_model,
        projection_dim=int(cfg.get("projection_dim", 768)),
        logit_scale_init=float(cfg.get("logit_scale_init", 0.07)),
        use_gather=bool(cfg.get("gather", True)),
        vessel_loss_weight=float(cfg.get("vessel_loss_weight", 0.2)),
        freeze_image=bool(cfg.get("freeze_image", False)),
        freeze_text=bool(cfg.get("freeze_text", False)),
    )
    model = UnrealCLIP(model_config)
    if init_checkpoint:
        load_checkpoint(model, init_checkpoint, strict=True, verbose=is_main_process())
    model.to(device)
    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )

    window = tuple(cfg.get("window", [-500, 1000]))
    train_set = CCTAPretrainingDataset(
        json_path=cfg.data_path,
        split=cfg.get("train_split", "train"),
        data_root=cfg.get("data_root", ""),
        window=window,
        in_channels=int(cfg.get("in_channels", 3)),
        augment=True,
        limit=cfg.get("train_limit"),
    )
    collator = UnrealCLIPCollator(
        tokenizer=tokenizer,
        pu_supervision=PUSupervision(semantic_base),
        sampler=sampler,
        n_flip=int(cfg.get("n_flip", 2)),
        graded=bool(cfg.get("use_graded_labels", True)),
        max_length=int(cfg.get("max_length", 512)),
        vessel_max_length=int(cfg.get("vessel_max_length", 64)),
        seed=int(cfg.get("seed", 2024)) + rank,
    )
    distributed_sampler = DistributedSampler(
        train_set,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
        seed=int(cfg.get("seed", 2024)),
    ) if distributed else None
    loader_generator = torch.Generator()
    loader_generator.manual_seed(int(cfg.get("seed", 2024)))
    train_loader = DataLoader(
        train_set,
        batch_size=int(cfg.get("batch_size", 6)),
        shuffle=distributed_sampler is None,
        sampler=distributed_sampler,
        num_workers=int(cfg.get("num_workers", 8)),
        pin_memory=device.type == "cuda",
        drop_last=True,
        collate_fn=collator,
        persistent_workers=int(cfg.get("num_workers", 8)) > 0,
        worker_init_fn=_seed_worker,
        generator=loader_generator,
    )

    steps_per_epoch = len(train_loader)
    if steps_per_epoch == 0:
        raise ValueError("The training loader is empty; reduce batch size or add data")
    max_steps = int(cfg.get("max_steps", 0) or cfg.get("epochs", 50) * steps_per_epoch)
    optimizer = build_optimizer(
        model,
        lr=float(cfg.get("lr", 1e-5)),
        weight_decay=float(cfg.get("weight_decay", 0.1)),
    )
    scheduler = build_scheduler(
        optimizer, max_steps, float(cfg.get("warmup_ratio", 0.03))
    )

    save_steps = int(cfg.get("save_steps", 1000))
    log_steps = int(cfg.get("log_steps", 100))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    use_adaptive = bool(cfg.get("use_adaptive_sampling", True))
    precision = cfg.get("precision", "bf16")
    global_step = 0
    epoch = 0
    model.train()
    started = time.time()
    clip_meter, pu_meter, total_meter = RunningMeter(), RunningMeter(), RunningMeter()

    while global_step < max_steps:
        if distributed_sampler is not None:
            distributed_sampler.set_epoch(epoch)
        for batch in train_loader:
            batch = move_to_device(batch, device)
            with autocast_context(device, precision):
                output = model(
                    images=batch["images"],
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    vessel_input_ids=batch["vessel_input_ids"],
                    vessel_attention_mask=batch["vessel_attention_mask"],
                    vessel_labels=batch["vessel_labels"],
                )
                loss = output["loss"]

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    grad_clip,
                )
            optimizer.step()
            scheduler.step()

            if use_adaptive:
                sampler.update_from_logits(
                    output["vessel_logits"],
                    batch["vessel_labels"],
                    batch["vessel_flipped_mask"],
                    batch["vessel_bucket_indices"],
                )

            global_step += 1
            clip_meter.update(output["clip_loss"].item())
            pu_meter.update(output["pu_loss"].item())
            total_meter.update(loss.item())
            if log_steps and global_step % log_steps == 0 and is_main_process():
                message = (
                    f"epoch={epoch} step={global_step}/{max_steps} "
                    f"loss={total_meter.average:.4f} clip={clip_meter.average:.4f} "
                    f"pu={pu_meter.average:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                    f"elapsed={time.time() - started:.0f}s"
                )
                print(message, flush=True)
                print(f"[sampler] probs={[round(p, 4) for p in sampler.sampling_probs]}", flush=True)
                with open(os.path.join(output_dir, "train.log"), "a", encoding="utf-8") as handle:
                    handle.write(message + "\n")
                clip_meter.reset()
                pu_meter.reset()
                total_meter.reset()

            if save_steps and global_step % save_steps == 0:
                _save(model, sampler, output_dir, global_step)
            if global_step >= max_steps:
                break
        epoch += 1

    _save(model, sampler, output_dir, global_step)
    barrier()
    if dist.is_initialized():
        dist.destroy_process_group()
