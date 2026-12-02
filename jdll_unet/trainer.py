"""Simple Appose-friendly PyTorch training loop."""

from __future__ import annotations

import json
import logging
import math
import os
import random
import shutil
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import imageio.v3 as imageio
import numpy as np
import torch
from torch.utils.data import DataLoader

from .augment import apply_tensor_photometric_augmentation
from .callbacks import CallbackDispatcher
from .config import (
    AUTO,
    ArchitectureConfig,
    PostprocessingConfig,
    TrainingConfig,
    architecture_defaults,
    default_augmentation_profile,
    default_foreground_probability,
    default_learning_rate,
    default_log_update_interval,
    default_mixed_precision,
    default_progress_update_interval,
    model_folder_config,
    parse_training_config,
    resolve_architecture_training_defaults,
    resolve_device,
    resolve_steps_per_epoch,
    resolve_validation_config,
    write_json,
)
from .dataset import JdllSegmentationDataset, make_dataset, partition_empty_pairs
from .device_ops import MPS_3D_NOTICE, autocast_context, validate_device_dimensions
from .errors import DatasetError, ModelLoadError, TrainingError
from .finetune import (
    FineTuneReport,
    SourceModel,
    initialize_finetune_model,
    resolve_finetune_learning_rates,
    resolve_source_model,
)
from .geometry import load_domain_image, load_domain_mask
from .image_reading import current_read_session, image_reading_session
from .io import ImageMaskPair, normalize_image
from .losses import compute_loss, primary_logits
from .metrics import SemanticDice, compute_metrics, primary_metric
from .model import build_unet
from .planning import (
    resample_image_mask,
    resample_mask,
    resolve_context_stride,
    restore_continuous_maps,
)
from .postprocess import postprocess_instance
from .prefetch import BatchPrefetcher
from .scale import (
    InstanceSizeEstimate,
    aggregate_instance_statistics,
    instance_scale_factor,
)
from .schedulers import LearningRateScheduler
from .semantic_scale import IndexedRegions, semantic_scale_diagnostics
from .spatial_augment import SpatialImageBatch, collate_spatial_samples
from .targets import boundary_target, complete_device_targets
from .training_geometry import resolve_training_geometry
from .validation_control import FullValidationSchedule, ValidationControl
from .validation_metrics import InstancePQAccumulator, reconstruction_candidates
from .validation_previews import PreviewAnchor, save_enlarged_previews
from .validation_sampling import PlannedValidationDataset
from .volumetric_validation import full_validation, regular_validation


class PlanningCancelled(Exception):
    """Internal cooperative stop before any model/optimizer state exists."""


class TrainingStopped(Exception):
    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__("Training cancelled")
        self.result = result


def _setup_logging(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"jdll_unet.training.{output_dir}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(output_dir / "training.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _available_memory_bytes(device: torch.device) -> int | None:
    if device.type == "cuda":
        try:
            device_index = (device.index if device.index is not None else torch.cuda.current_device())
            free_bytes, _total_bytes = torch.cuda.mem_get_info(device_index)
            return int(free_bytes)
        except (RuntimeError, TypeError, ValueError):
            return None

    if device.type == "cpu":
        try:
            return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
        except (AttributeError, OSError, ValueError):
            return None
    return None


def _move_target(
    target: torch.Tensor | dict[str, torch.Tensor], device: torch.device
) -> torch.Tensor | dict[str, torch.Tensor]:
    if isinstance(target, dict):
        return {key: value.to(device, non_blocking=True) for key, value in target.items()}
    return target.to(device, non_blocking=True)


def _mean_dict(values: list[dict[str, float]]) -> dict[str, float]:
    if not values:
        return {}
    keys = sorted(set().union(*(item.keys() for item in values)))
    return {key: float(np.mean([item[key] for item in values if key in item])) for key in keys}


def _full_volume_validation(
    model: torch.nn.Module,
    pairs: list[ImageMaskPair],
    *,
    task: str,
    dimensions: str,
    device: torch.device,
    patch_size: tuple[int, ...],
    normalization: object,
    context_slices: int,
    context_policy: str,
    context_fixed_stride: int,
    context_target_spacing: float | None,
    case_spacings: dict[str, tuple[float, float, float]],
    target_spacing: tuple[float, float, float] | None,
    instance_sizes: dict[str, float] | None = None,
    target_object_size: float | None = None,
    semantic_scales: dict | None = None,
    label_values: list[int] | None = None,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    scale_mode: str = "canonical",
    check_cancel: Any = None,
    tile_batch_size: int = 1,
    postprocessing: PostprocessingConfig | None = None,
    candidate_count: int = 3,
    target_cache: dict | None = None,
) -> dict[str, Any]:
    from .infer import _context_stack, tiled_predict
    from .targets import prepare_target

    per_case: dict[str, float] = {}
    per_case_metrics: dict[str, dict[str, float]] = {}
    evaluated_centers: dict[str, list[int] | None] = {}
    semantic = SemanticDice() if task == "multiclass_semantic" else None
    instance = (InstancePQAccumulator(postprocessing or PostprocessingConfig(), candidate_count, target_cache, check_cancel)
                if task == "instance_friendly" else None)
    for pair in pairs:
        if check_cancel is not None:
            check_cancel()
        image = load_domain_image(pair, dimensions)
        mask = load_domain_mask(pair, dimensions)
        spacing = case_spacings.get(pair.stem, (1.0, 1.0, 1.0))
        object_size = (instance_sizes or {}).get(pair.stem)
        scale = (
            instance_scale_factor(target_object_size, object_size, mode=scale_mode,
                                  min_scale=min_scale, max_scale=max_scale)
            if object_size and target_object_size
            else 1.0
        )
        image = normalize_image(image, normalization) if dimensions != "2d" or image.ndim == 3 else image
        if dimensions == "3d" and target_spacing is not None:
            image, _ = resample_image_mask(image, mask, spacing, target_spacing)
        is_plane_volume = mask.ndim == 3 and dimensions in {"2d", "2.5d"}
        centers = (
            pair.eligible_centers
            if pair.eligible_centers is not None
            else tuple(range(mask.shape[0]))
            if is_plane_volume
            else None
        )
        evaluated_centers[pair.stem] = (
            [z + (pair.region[0][0] if pair.region else 0) for z in centers] if centers is not None else None
        )
        metrics = []
        case_semantic = SemanticDice() if semantic is not None else None
        for z in centers if centers is not None else (None,):
            if check_cancel is not None:
                check_cancel()
            if dimensions == "2.5d":
                assert z is not None
                stride = resolve_context_stride(
                    context_policy,
                    fixed_stride=context_fixed_stride,
                    target_spacing=context_target_spacing,
                    z_spacing=spacing[0],
                )
                current_image = _context_stack(image, z, context_slices, stride)
            elif z is not None:
                current_image = normalize_image(image[:, z], normalization)
            else:
                current_image = image
            current_mask = mask[z] if z is not None else mask
            factors = (semantic_scales or {}).get(pair.stem, (scale,) * (current_image.ndim - 1))
            if any(value != 1 for value in factors):
                size = tuple(max(1, round(length * value)) for length, value in zip(current_image.shape[1:], factors, strict=True))
                current_image = torch.nn.functional.interpolate(
                    torch.from_numpy(np.ascontiguousarray(current_image[None])),
                    size=size,
                    mode="trilinear" if dimensions == "3d" else "bilinear",
                    align_corners=False,
                )[0].numpy()
            logits = tiled_predict(model, current_image, device, patch_size, overlap=0.5,
                                   batch_size=tile_batch_size)
            if not np.isfinite(logits).all():
                raise TrainingError(f"Non-finite full-validation prediction for {pair.stem}")
            if logits.shape[1:] != current_mask.shape:
                logits = restore_continuous_maps(logits, current_mask.shape)
            if instance is not None:
                from scipy.special import expit

                instance.update(expit(logits), current_mask, pair.stem,
                                ("full", pair.stem, z), spacing=spacing if dimensions == "3d" else None)
                continue
            target = prepare_target(
                task,
                current_mask,
                label_values=label_values,
                spacing=spacing if dimensions == "3d" else None,
                validity=np.ones(current_mask.shape, dtype=bool),
                canonicalize_instances=current_read_session().annotations is None,
            )
            assert isinstance(target, dict)
            tensors = {key: torch.from_numpy(value[None]) for key, value in target.items()}
            if semantic is not None:
                for accumulator in (case_semantic, semantic):
                    accumulator.update(torch.from_numpy(logits[None]), tensors["semantic"], tensors.get("valid"))
            else:
                metrics.append(compute_metrics(task, torch.from_numpy(logits[None]), tensors))
        per_case_metrics[pair.stem] = case_semantic.result() if case_semantic is not None else _mean_dict(metrics)
        per_case[pair.stem] = primary_metric(task, per_case_metrics[pair.stem])
    if instance is not None:
        reconstruction = instance.result()
        return {"panoptic_quality": reconstruction["panoptic_quality"], "reconstruction": reconstruction,
                "per_case_metrics": {case: {"panoptic_quality": score}
                                     for case, score in reconstruction["per_case"].items()},
                "evaluated_centers": evaluated_centers}
    if not per_case:
        raise DatasetError("Full validation has no eligible real targets")
    return {
        "mean_dice": semantic.result()["mean_dice"] if semantic is not None else float(np.mean(list(per_case.values()))),
        "per_case_dice": per_case,
        "per_case_metrics": per_case_metrics,
        "evaluated_centers": evaluated_centers,
    }


def _sample_pairs(pairs: list[ImageMaskPair], sample_limit: int) -> list[ImageMaskPair]:
    if len(pairs) <= sample_limit:
        return pairs
    if sample_limit == 1:
        return [pairs[0]]
    indexes = np.linspace(0, len(pairs) - 1, num=sample_limit, dtype=int)
    return [pairs[int(index)] for index in indexes]


def _estimate_target_sparsity(
    pairs: list[ImageMaskPair],
    task: str,
    sample_limit: int,
    dimensions: str,
) -> dict[str, float | int | None]:
    sampled = _sample_pairs(pairs, sample_limit)
    foreground_pixels = 0
    boundary_pixels = 0
    total_pixels = 0
    for pair in sampled:
        mask = load_domain_mask(pair, dimensions=dimensions)
        foreground_pixels += int(np.count_nonzero(mask))
        total_pixels += int(mask.size)
        if task == "instance_friendly":
            planes = mask if dimensions in {"2d", "2.5d"} and mask.ndim == 3 else (mask,)
            boundary_pixels += sum(int(np.count_nonzero(boundary_target(plane))) for plane in planes)

    foreground_ratio = float(foreground_pixels / total_pixels) if total_pixels else 0.0
    boundary_ratio = float(boundary_pixels / total_pixels) if total_pixels and task == "instance_friendly" else None
    return {
        "sample_count": len(sampled),
        "foreground_ratio": foreground_ratio,
        "boundary_ratio": boundary_ratio,
    }


def _resolve_loss_weights(
    train_config: Any,
    train_pairs: list[ImageMaskPair],
    task: str,
    dimensions: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    weights = dict(train_config.loss_weights)
    if not train_config.auto_focal:
        return weights, {
            "sample_count": 0,
            "foreground_ratio": None,
            "boundary_ratio": None,
            "auto_focal_enabled": False,
            "foreground_focal_enabled": weights.get("focal", 0.0) > 0,
            "boundary_focal_enabled": weights.get("boundary_focal", 0.0) > 0,
        }

    stats = _estimate_target_sparsity(train_pairs, task, train_config.auto_focal_sample_limit, dimensions)
    if train_config.auto_focal and stats["foreground_ratio"] <= train_config.auto_focal_foreground_threshold:
        weights["focal"] = max(weights.get("focal", 0.0), train_config.auto_focal_weight)
    if (
        train_config.auto_focal
        and task == "instance_friendly"
        and stats["boundary_ratio"] is not None
        and stats["boundary_ratio"] <= train_config.auto_focal_boundary_threshold
    ):
        weights["boundary_focal"] = max(weights.get("boundary_focal", 0.0), train_config.auto_boundary_focal_weight)
    stats["auto_focal_enabled"] = bool(train_config.auto_focal)
    stats["foreground_focal_enabled"] = weights.get("focal", 0.0) > 0
    stats["boundary_focal_enabled"] = weights.get("boundary_focal", 0.0) > 0
    return weights, stats


def _training_dtype(mixed_precision: bool, device: torch.device) -> torch.dtype:
    if mixed_precision and device.type == "cuda":
        with torch.cuda.device(device):
            try:
                supported = torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:  # Older torch has no emulation argument.
                supported = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
        if supported:
            return torch.bfloat16
    # FP16 can overflow finite UNet activations before gradient scaling applies.
    return torch.float32


def _check_optimizer_update(
    model: torch.nn.Module, losses: list[torch.Tensor], *, epoch: int, step: int
) -> None:
    loss_finite = torch.isfinite(torch.stack(losses)).all()
    norms = [torch.linalg.vector_norm(parameter.grad.detach()) for parameter in model.parameters()
             if parameter.grad is not None]
    gradient_finite = torch.isfinite(torch.stack(norms)).all() if norms else torch.ones_like(loss_finite)
    # One host transfer per optimizer update, not per layer or microbatch.
    loss_ok, gradients_ok = torch.stack((loss_finite, gradient_finite)).cpu().tolist()
    if not loss_ok or not gradients_ok:
        reason = "loss" if not loss_ok else "gradients or gradient norms"
        raise TrainingError(
            f"Non-finite training {reason} at epoch {epoch}, optimizer step {step}; "
            "the optimizer update was not applied. Check input data and numerical stability."
        )


def _tensor_losses_to_float(
    losses: dict[str, torch.Tensor], *, context: str = "loss reporting"
) -> dict[str, float]:
    if not losses:
        return {}
    keys = list(losses)
    values = torch.stack([losses[key].detach().float() for key in keys]).cpu().tolist()
    result = {key: float(value) for key, value in zip(keys, values, strict=True)}
    invalid = [key for key, value in result.items() if not math.isfinite(value)]
    if invalid:
        raise TrainingError(f"Non-finite {context}: {', '.join(invalid)}")
    return result


def _accumulate_tensor_losses(
    sums: dict[str, torch.Tensor],
    losses: dict[str, torch.Tensor],
) -> None:
    for key, value in losses.items():
        detached = value.detach().float()
        if key not in sums:
            sums[key] = detached.clone()
        else:
            sums[key].add_(detached)


def _mean_tensor_losses(
    sums: dict[str, torch.Tensor],
    count: int,
) -> dict[str, torch.Tensor]:
    if count <= 0:
        return {}
    return {key: value / count for key, value in sums.items()}


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f".{dst.name}.tmp")
    shutil.copyfile(src, tmp_path)
    os.replace(tmp_path, dst)


def _atomic_image_write(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp{path.suffix}")
    imageio.imwrite(tmp_path, image)
    os.replace(tmp_path, path)


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LearningRateScheduler | None,
    epoch: int,
    task: str,
    arch: ArchitectureConfig,
    metrics: dict[str, Any],
    model_config: dict[str, Any],
    scaler=None,
) -> None:
    reconstruction = metrics.get("full_validation", {}).get("reconstruction") or metrics.get("validation_reconstruction")
    if task == "instance_friendly" and reconstruction is not None:
        model_config = {**model_config, "postprocessing": reconstruction["postprocessing"]}
    payload = {
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "task": task,
            "model_config": model_config,
            "architecture_config": asdict(arch),
            "metrics": metrics,
        }
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    payload["parameter_groups"] = [[names[id(p)] for p in group["params"]] for group in optimizer.param_groups]
    payload["rng_state"] = {"python": random.getstate(), "numpy": np.random.get_state(),
                            "torch": torch.get_rng_state(),
                            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}
    _atomic_torch_save(payload, path)


def _better_checkpoint(task: str, score: float, loss: float, best_score: float, best_loss: float) -> bool:
    return score > best_score or score == best_score and (loss < best_loss if task == "instance_friendly" else True)


def _restore_completed_epoch(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LearningRateScheduler,
    model_config: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Internal recovery for a completed epoch, retaining model selection history."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved = json.loads(json.dumps(checkpoint["model_config"]))
    current = json.loads(json.dumps(model_config))
    volumetric = current["architecture_config"].get("dimensions") in {"2.5d", "3d"}
    if (volumetric or current["task"] == "instance_friendly") and saved.get("validation_selection") != current.get("validation_selection"):
        raise TrainingError("Cannot resume with changed validation checkpoint selection; start a new run or fine-tune")
    if volumetric and validation_data is not None:
        state_path = checkpoint_path.parent / "validation_state.json"
        if not state_path.is_file():
            raise TrainingError("Cannot resume: full-validation scheduling state is missing")
        validation_state = json.loads(state_path.read_text())
        if validation_state.get("epoch") != checkpoint["epoch"]:
            raise TrainingError("Cannot resume: full-validation scheduling state does not match the completed checkpoint")
    for key in ("task", "architecture_config", "label_values", "normalization"):
        if key == "architecture_config":
            saved[key] = asdict(ArchitectureConfig.from_dict(saved[key]))
            current[key] = asdict(ArchitectureConfig.from_dict(current[key]))
        if saved.get(key) != current.get(key):
            raise TrainingError(f"Cannot resume: {key} differs from the checkpoint")
    # Caching and bounded prefetch change execution, not samples or optimization.
    ignored = {"model_name", "output_dir", "dataset_plan_path", "data_cache_mb", "batch_prefetch",
               "preferred_patch_size", "isotropic_reference_patch_size"}
    old_training = {key: value for key, value in saved["training"].items() if key not in ignored}
    new_training = {key: value for key, value in current["training"].items() if key not in ignored}
    for training in (old_training, new_training):
        if isinstance(training.get("lr_scheduler"), dict):
            training["lr_scheduler"].setdefault("warmup_fraction", 0.0)
            training["lr_scheduler"].setdefault("warmup_start_factor", 0.01)
        if isinstance(training.get("instance_scale_normalization"), dict):
            training["instance_scale_normalization"].setdefault("mode", "canonical")
            training["instance_scale_normalization"].setdefault("aggressive_scale_jitter", [0.35, 2.0])
            training["instance_scale_normalization"].setdefault("aggressive_jitter_probability", 0.30)
        if isinstance(training.get("augmentation"), dict):
            for name, value in (("cutout_probability", 0.5), ("cutout_max_fraction", 0.0),
                                ("cutout_diameter_fraction", 0.5), ("cutout_max_attempts", 2048)):
                training["augmentation"].setdefault(name, value)
            training["augmentation"].setdefault("jitter_distribution", "log_uniform")
            training["augmentation"].setdefault("aggressive_scale_jitter", [0.35, 2.0])
            training["augmentation"].setdefault("aggressive_jitter_probability", 0.30)
    if old_training != new_training:
        differences = sorted(key for key in old_training.keys() | new_training.keys()
                             if old_training.get(key) != new_training.get(key))
        raise TrainingError(f"Cannot resume with changed training settings: {', '.join(differences)}")
    epoch = checkpoint["epoch"]
    record = checkpoint["metrics"]
    state = checkpoint["scheduler_state_dict"]
    if (record.get("validation_pending") or record.get("cancelled")
            or state["epoch_count"] != epoch
            or state["step_count"] != epoch * new_training["steps_per_epoch"]):
        raise TrainingError("Resume requires a completed, validated epoch checkpoint")
    if not 0 < epoch < new_training["epochs"]:
        raise TrainingError("Checkpoint has no remaining epochs to train")
    saved_metrics = json.loads((checkpoint_path.parent / "metrics.json").read_text())
    history = saved_metrics["history"]
    if [row["epoch"] for row in history] != list(range(1, epoch + 1)) or history[-1] != record:
        raise TrainingError("Cannot resume: metric history does not match the checkpoint epoch")
    full_best = -float("inf")
    full_bad = 0
    scores = []
    best_score = -float("inf")
    best_loss = float("inf")
    best_epoch = None
    for row in history:
        if "full_validation" in row:
            score = float(row["full_validation"]["panoptic_quality"] if current["task"] == "instance_friendly"
                          else row["full_validation"]["mean_dice"])
            full_bad = 0 if score > full_best else full_bad + 1
            full_best = max(full_best, score)
        if volumetric or new_training["validation"]["mode"] == "light" or not new_training["validation"]["full_every"]:
            scores.append(primary_metric(current["task"], row["val_metrics"]))
        elif "full_validation" in row:
            scores.append(float(row["full_validation"]["panoptic_quality"] if current["task"] == "instance_friendly"
                                else row["full_validation"]["mean_dice"]))
        else:
            continue
        loss = float(row["val_losses"]["total_loss"])
        if _better_checkpoint(current["task"], scores[-1], loss, best_score, best_loss):
            best_score, best_loss, best_epoch = scores[-1], loss, row["epoch"]
    if saved_metrics["best_score"] != (best_score if math.isfinite(best_score) else None):
        raise TrainingError("Cannot resume: best score does not match the metric history")
    best_path = checkpoint_path.parent / "weights_best.pt"
    if scores:
        if not best_path.is_file():
            raise TrainingError("Cannot resume: best checkpoint is missing")
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        if best["epoch"] != best_epoch or best["metrics"] != history[best["epoch"] - 1]:
            raise TrainingError("Cannot resume: best checkpoint does not match the metric history")
        if current["task"] == "instance_friendly":
            model_config["postprocessing"] = best["model_config"]["postprocessing"]
        del best
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(state)
    rng = checkpoint.get("rng_state")
    if rng is not None:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
    if checkpoint_path.parent.resolve() != output_dir.resolve():
        _atomic_copy(checkpoint_path, output_dir / "weights_last.pt")
        if scores:
            _atomic_copy(best_path, output_dir / "weights_best.pt")
            _atomic_copy(best_path, output_dir / "model.pt")
        write_json(output_dir / "metrics.json", saved_metrics)
        if volumetric:
            for name in ("validation_state.json", "full_validation_metrics.json"):
                source = checkpoint_path.parent / name
                if source.exists():
                    _atomic_copy(source, output_dir / name)
    write_json(output_dir / "config.json", model_config)
    return {"epoch": epoch, "step": state["step_count"], "history": history,
            "best_score": best_score, "full_validation_best": full_best, "full_validation_bad": full_bad,
            "best_loss": best_loss,
            "rng_restored": rng is not None}


def _save_previews(
    output_dir: Path,
    epoch: int,
    task: str,
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    preview_count: int,
    postprocessing: dict[str, Any] | None = None,
    *,
    scope: str = "validation",
) -> dict[str, str] | None:
    if preview_count <= 0:
        return None
    preview_dir = output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    saved: list[dict[str, Any]] = []
    model.eval()
    with torch.inference_mode():
        for images, target_batch in loader:
            images = images.to(device)
            logits = primary_logits(model(images)).detach().cpu()
            images_cpu = images.detach().cpu().numpy()
            target_cpu = _target_to_numpy(target_batch)
            support = target_batch.get("valid") if isinstance(target_batch, dict) else None
            predictions = _predictions_to_visual_targets(task, logits, support, postprocessing)
            for idx in range(images_cpu.shape[0]):
                if len(saved) >= preview_count:
                    break
                base = f"preview_{len(saved):03d}"
                image_path = (preview_dir / f"{base}_image.png").resolve()
                target_path = (preview_dir / f"{base}_target.png").resolve()
                pred_path = (preview_dir / f"{base}_prediction.png").resolve()
                overlay_path = (preview_dir / f"{base}_overlay.png").resolve()
                z_index = _preview_z_index(images_cpu[idx])
                preview_image = images_cpu[idx]
                if getattr(loader.dataset, "dimensions", None) == "2.5d":
                    context = cast(JdllSegmentationDataset, loader.dataset).context_slices
                    preview_image = preview_image[context // 2 :: context]
                image_rgb = _image_preview_rgb(preview_image, z_index)
                target_rgb = _target_preview_rgb(task, target_cpu, idx, z_index)
                pred_rgb = _prediction_preview_rgb(task, predictions[idx], z_index)
                if isinstance(target_cpu, dict) and "valid" in target_cpu:
                    valid = _slice_for_preview(target_cpu["valid"][idx, 0], z_index)
                    image_rgb[~valid] = 0
                    target_rgb[~valid] = 0
                    pred_rgb[~valid] = 0
                    validity_path = (preview_dir / f"{base}_validity.png").resolve()
                    _atomic_image_write(validity_path, valid.astype(np.uint8) * 255)
                overlay_rgb = _overlay_prediction(image_rgb, pred_rgb)
                _atomic_image_write(image_path, image_rgb)
                _atomic_image_write(target_path, target_rgb)
                _atomic_image_write(pred_path, pred_rgb)
                _atomic_image_write(overlay_path, overlay_rgb)
                saved.append(
                    {
                        "index": len(saved),
                        "image_path": str(image_path),
                        "target_path": str(target_path),
                        "prediction_path": str(pred_path),
                        "overlay_path": str(overlay_path),
                        "z_index": z_index,
                        "validity_path": str(validity_path)
                        if isinstance(target_cpu, dict) and "valid" in target_cpu
                        else None,
                        **(loader.dataset.provenance(len(saved)) if hasattr(loader.dataset, "provenance") else {}),
                    }
                )
            if len(saved) >= preview_count:
                break
    preview_path = (preview_dir / f"epoch_{epoch:04d}.json").resolve()
    latest_path = (preview_dir / "latest.json").resolve()
    payload = {"epoch": epoch, "task": task, "scope": scope, "items": saved}
    write_json(preview_path, payload)
    write_json(latest_path, payload)
    return {"preview_path": str(preview_path), "latest_preview_path": str(latest_path)}


def _target_to_numpy(target: torch.Tensor | dict[str, torch.Tensor]) -> np.ndarray | dict[str, np.ndarray]:
    if isinstance(target, dict):
        return {key: value.detach().cpu().numpy() for key, value in target.items()}
    return target.detach().cpu().numpy()


def _normalize_uint8(array: np.ndarray) -> np.ndarray:
    arr = array.astype(np.float32, copy=False)
    lo = float(np.nanmin(arr))
    hi = float(np.nanmax(arr))
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def _preview_z_index(image: np.ndarray) -> int | None:
    return int(image.shape[1] // 2) if image.ndim == 4 else None


def _slice_for_preview(array: np.ndarray, z_index: int | None) -> np.ndarray:
    if z_index is not None and array.ndim >= 3:
        return array[z_index]
    return array


def _image_preview_rgb(image: np.ndarray, z_index: int | None = None) -> np.ndarray:
    if z_index is not None:
        image = image[:, z_index]
    if image.shape[0] >= 3:
        channels = [_normalize_uint8(image[channel]) for channel in range(3)]
        return np.stack(channels, axis=-1)
    gray = _normalize_uint8(image[0])
    return np.stack([gray, gray, gray], axis=-1)


def _label_to_rgb(labels: np.ndarray) -> np.ndarray:
    labels = labels.astype(np.int64, copy=False)
    rgb = np.zeros((*labels.shape, 3), dtype=np.uint8)
    nonzero = labels != 0
    rgb[..., 0] = ((labels * 37) % 255).astype(np.uint8)
    rgb[..., 1] = ((labels * 73) % 255).astype(np.uint8)
    rgb[..., 2] = ((labels * 109) % 255).astype(np.uint8)
    rgb[~nonzero] = 0
    return rgb


def _predictions_to_visual_targets(task: str, logits: torch.Tensor, validity: torch.Tensor | None = None,
                                   postprocessing: dict[str, Any] | None = None) -> np.ndarray:
    if task == "multiclass_semantic":
        return torch.argmax(logits, dim=1).numpy()
    probabilities = torch.sigmoid(logits).numpy()
    support = None
    if validity is not None:
        support = validity.detach().cpu().numpy()
        probabilities = np.where(support, probabilities, 0)
    if task == "instance_friendly":
        if support is not None:
            probabilities[:, 0][~support[:, 0]] = -1
        predictions = []
        for index, item in enumerate(probabilities):
            processed = postprocess_instance(
                item[0], item[1], item[2] if item.shape[0] >= 3 else None, **(postprocessing or {})
            )
            if support is not None:
                processed["labels"][~support[index, 0]] = 0
            predictions.append(processed["labels"])
        return np.stack(predictions, axis=0)
    return (probabilities[:, 0] >= 0.5).astype(np.uint8)


def _target_preview_rgb(
    task: str, target: np.ndarray | dict[str, np.ndarray], index: int, z_index: int | None = None
) -> np.ndarray:
    if isinstance(target, dict) and "semantic" in target:
        target = target["semantic"]
    if isinstance(target, dict):
        instances = target.get("instances")
        if instances is not None:
            return _label_to_rgb(_slice_for_preview(instances[index, 0], z_index))
        foreground = target.get("foreground")
        if foreground is None:
            raise ValueError("Instance preview target is missing foreground")
        return _label_to_rgb(_slice_for_preview((foreground[index, 0] > 0.5).astype(np.uint8), z_index))
    if task == "binary_semantic":
        return _label_to_rgb(_slice_for_preview((target[index, 0] > 0.5).astype(np.uint8), z_index))
    return _label_to_rgb(_slice_for_preview(target[index], z_index))


def _prediction_preview_rgb(task: str, prediction: np.ndarray, z_index: int | None = None) -> np.ndarray:
    prediction = _slice_for_preview(prediction, z_index)
    if task == "binary_semantic":
        return _label_to_rgb(prediction.astype(np.uint8))
    return _label_to_rgb(prediction.astype(np.uint32))


def _overlay_prediction(image_rgb: np.ndarray, prediction_rgb: np.ndarray) -> np.ndarray:
    mask = np.any(prediction_rgb != 0, axis=-1)
    overlay = image_rgb.copy()
    overlay[mask] = np.clip(0.6 * overlay[mask] + 0.4 * prediction_rgb[mask], 0, 255).astype(np.uint8)
    return overlay


def train(config: dict[str, Any] | TrainingConfig, task: Any = None, *, control: ValidationControl | None = None) -> dict[str, Any]:
    runtime: dict[str, Any] = {}
    try:
        if CallbackDispatcher(task).cancel_requested():
            raise PlanningCancelled()
        with image_reading_session(CallbackDispatcher(task).emit):
            completed = False
            try:
                result = _train(config, task, control=control, _runtime=runtime)
                runtime["cancelled"] = result.get("cancelled", False)
                completed = True
                return result
            finally:
                prefetcher = runtime.get("batch_prefetcher")
                if prefetcher is not None:
                    # A queued warning callback must not replace a training error.
                    prefetcher.close(flush_events=completed)
    except TrainingStopped as exc:
        return exc.result
    except PlanningCancelled:
        payload: dict[str, Any] = {"cancelled": True, "phase": "planning"}
        CallbackDispatcher(task).emit("cancelled", message="Training cancelled during dataset planning", **payload)
        return payload
    except Exception as exc:
        CallbackDispatcher(task).emit("error", message=str(exc), error_class=type(exc).__name__)
        raise
    finally:
        schedule = runtime.get("full_validation_schedule")
        if schedule is not None:
            try:
                schedule.close(cancelled=CallbackDispatcher(task).cancel_requested() or runtime.get("cancelled", False))
            except Exception:
                logging.getLogger(__name__).exception("Could not publish full-validation control closure")
        output = config.output_dir if isinstance(config, TrainingConfig) else config.get("output_dir")
        logger = logging.Logger.manager.loggerDict.get(f"jdll_unet.training.{output}")
        if isinstance(logger, logging.Logger):
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)


def _train(
    config: dict[str, Any] | TrainingConfig, task: Any = None, *, resume_from: Path | None = None,
    control: ValidationControl | None = None, _runtime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    runtime = _runtime if _runtime is not None else {}
    full_schedule: FullValidationSchedule | None = None
    source_model: SourceModel | None = None
    resume_architecture: ArchitectureConfig | None = None
    if isinstance(config, TrainingConfig):
        config = config.request_dict()
    if resume_from is not None:
        saved_config_path = resume_from.parent / "config.json"
        if saved_config_path.is_file():
            saved_configuration = json.loads(saved_config_path.read_text())
            saved_training = saved_configuration.get("training", {})
            if saved_configuration.get("architecture_config"):
                resume_architecture = ArchitectureConfig.from_dict(saved_configuration["architecture_config"])
            saved_scale = saved_training.get("instance_scale_normalization", {})
            raw_scale = config.get("instance_scale_normalization")
            requested_scale = {} if raw_scale is None or raw_scale == AUTO else dict(raw_scale)
            config = {**config, "instance_scale_normalization": {
                "mode": "canonical", **saved_scale, **{k: v for k, v in requested_scale.items() if v != AUTO},
            }}
            for key in ("patch_size", "augmentation", "lr_scheduler", "learning_rate"):
                if config.get(key, AUTO) == AUTO and key in saved_training:
                    config[key] = saved_training[key]
    config = dict(config)
    run = config.pop("_jdll_run", None)
    checkpoint = None
    if run and run.selected:
        slot = run.selected
        path = run.parent / slot["state" if slot["restore"] else "weights"]
        config["base_model"] = str(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        original = checkpoint["model_config"]["training"]
        for name in ("lr_scheduler", "optimizer"):
            if name in original:
                setting = original[name]
                config[name] = {k:v for k,v in setting.items() if k != "step_scope"} if isinstance(setting, dict) else setting
    resolved_request: dict[str, Any] | TrainingConfig = config
    if isinstance(config, dict) and str(config.get("starting_point", "scratch")) in {"fine_tune", "finetune"}:
        if config.get("base_model") is None:
            raise ModelLoadError("base_model is required when starting_point is fine_tune")
        source_model = resolve_source_model(Path(config["base_model"]))
        requested_architecture = config.get("architecture")
        if requested_architecture not in (None, AUTO) and str(requested_architecture) != source_model.architecture.name:
            raise ModelLoadError(
                f"Fine-tuning architecture {requested_architecture!r} disagrees with source architecture "
                f"{source_model.architecture.name!r}"
            )
        resolved = dict(config)
        resolved["architecture"] = source_model.architecture.name
        if resolved.get("context_slices", AUTO) == AUTO:
            resolved["context_slices"] = source_model.architecture.context_slices
        for key, inherited_value in (
            ("deep_supervision", source_model.architecture.deep_supervision),
            ("model_normalization", source_model.architecture.normalization),
        ):
            if key in resolved and resolved[key] not in (None, AUTO, inherited_value):
                raise ModelLoadError(f"Fine-tuning must preserve source {key}={inherited_value!r}")
            resolved[key] = inherited_value
        if resolved.get("normalization", AUTO) == AUTO:
            resolved["normalization"] = source_model.model_config.get("normalization")
        if source_model.architecture.dimensions == "3d" and resolved.get("patch_size", AUTO) == AUTO:
            saved_patch = source_model.model_config.get("training", {}).get("patch_size")
            if saved_patch is not None:
                resolved["patch_size"] = saved_patch
        for key in ("context", "spacing", "instance_scale_normalization"):
            if source_model.architecture.dimensions == "2d" and key in {"context", "spacing"}:
                continue
            saved = source_model.model_config.get("training", {}).get(key)
            if isinstance(saved, dict):
                if key == "instance_scale_normalization":
                    saved = {"mode": "canonical", **saved}
                requested = resolved.get(key)
                if requested is None or requested == AUTO:
                    resolved[key] = saved
                elif isinstance(requested, dict):
                    resolved[key] = {**saved, **{k: v for k, v in requested.items() if v != AUTO}}
        resolved_request = resolved
    train_config = parse_training_config(
        resolved_request, source_architecture=source_model.architecture if source_model else None
    )
    if source_model is None and train_config.starting_point in {"fine_tune", "finetune"}:
        assert train_config.base_model is not None
        source_model = resolve_source_model(train_config.base_model)
    output_dir = train_config.output_dir
    callbacks = CallbackDispatcher(task)
    logger = _setup_logging(output_dir)
    _set_seed(train_config.seed)
    device = resolve_device(train_config.device)
    logger.info("Starting training on device=%s", device)
    logger.info("Training implementation: %s", Path(__file__).resolve())
    if source_model is not None and checkpoint is None:
        message = f"Fine-tuning from base LR {source_model.base_learning_rate:g}: backbone LR {source_model.base_learning_rate * 0.1:g}; adapted layers use {source_model.base_learning_rate:g} when present."
        if source_model.learning_rate_provenance == "fallback_default":
            message = "Original scratch LR could not be recovered; using fallback base LR 0.001. " + message
        logger.info(message)
        callbacks.emit(
            "warning" if source_model.learning_rate_provenance == "fallback_default" else "source_model_resolved",
            message=message,
            base_learning_rate=source_model.base_learning_rate,
            learning_rate_provenance=source_model.learning_rate_provenance,
            recovery_sources=source_model.recovery_sources,
        )

    architecture_probe = (
        source_model.architecture
        if source_model is not None
        else resume_architecture or architecture_defaults(train_config.architecture, normalization=train_config.model_normalization)
    )
    validate_device_dimensions(device, architecture_probe.dimensions)

    def emit_plan(event_type: str, **payload: Any) -> bool:
        logger.info("%s: %s", event_type, payload.get("message", ""))
        return callbacks.emit(event_type, **payload)

    def emit_full_progress(event_type: str, **payload: Any) -> bool:
        assert full_schedule is not None
        return emit_plan(event_type, **{"run_id": full_schedule.run_id, **(full_schedule.active or {}), **payload})

    current_read_session().emit = emit_plan

    active_training: dict[str, Any] = {}

    def check_cancel() -> None:
        if callbacks.cancel_requested():
            runtime["cancelled"] = True
            if active_training:
                raise TrainingStopped(
                    _cancel_training(
                        callbacks,
                        output_dir,
                        model,
                        optimizer,
                        lr_scheduler,
                        active_training["epoch"],
                        active_training["step"],
                        detected_task,
                        arch,
                        model_config,
                    )
                )
            raise PlanningCancelled()
        if full_schedule is not None:
            full_schedule.poll()

    geometry = resolve_training_geometry(
        train_config,
        architecture_probe,
        inherited=source_model is not None or resume_architecture is not None,
        continuation=run,
        parent_instance_scale=(source_model.model_config.get("instance_scale") if source_model else
                               checkpoint["model_config"].get("instance_scale") if checkpoint else None),
        parent_config=(source_model.model_config if source_model else checkpoint["model_config"] if checkpoint else None),
        device=device,
        available_memory=_available_memory_bytes(device),
        emit=emit_plan,
        check_cancel=check_cancel,
    )
    train_pairs, val_pairs = geometry.train, geometry.val
    if run and geometry.windows is None:
        run.record_domains(*[[(p.image, p.mask, p.region) for p in group] for group in (train_pairs, val_pairs)])
    dimensions = geometry.architecture.dimensions
    if device.type == "mps" and dimensions == "3d":
        emit_plan("warning", phase="device_compatibility", device="mps", execution="hybrid_3d", message=MPS_3D_NOTICE)
    volumetric = dimensions in {"2.5d", "3d"}
    resolve_validation_config(train_config, dimensions, geometry.architecture.name)
    detected_task = geometry.task
    resolve_architecture_training_defaults(train_config, geometry.architecture, detected_task)
    info = geometry.info
    dataset_plan = geometry.spacing
    case_spacings = {case.case: case.spacing for case in dataset_plan.cases}
    for case in dataset_plan.cases:
        write_json(
            output_dir / "resolved_spacings" / f"{case.case}.json",
            {"spacing": case.spacing, "source": case.source, "original_spacing": case.original_spacing},
        )
    _nonempty_train_pairs, empty_train_pairs = partition_empty_pairs(train_pairs, dimensions)
    _nonempty_val_pairs, empty_val_pairs = partition_empty_pairs(val_pairs, dimensions)
    source_input_channels = info.input_channels
    resolved_context_slices = geometry.architecture.context_slices
    output_channels = geometry.architecture.output_channels
    label_values = [1] if detected_task == "binary_semantic" else info.label_values
    deep_supervision = geometry.architecture.deep_supervision
    preferred_patch = geometry.memory.preferred_patch
    memory_plan = geometry.memory
    patch_size = memory_plan.resolved_patch
    batch_size = memory_plan.microbatch_cap
    microbatch_size = memory_plan.resolved_microbatch
    assert isinstance(patch_size, tuple)
    dataset_fingerprint = dataset_plan.to_dict()
    if detected_task in {"binary_semantic", "multiclass_semantic"}:

        def diagnostic_masks():
            from jdll_roi import indexed, open_index
            from .image_reading import current_read_session
            for pair in train_pairs:
                check_cancel()
                factor = float(np.prod((geometry.semantic_scales or {}).get(pair.stem, 1.)))
                if indexed(pair.mask):
                    if dimensions == "3d":
                        factor *= float(np.prod(np.asarray(case_spacings[pair.stem]) / dataset_plan.target_spacing))
                    values = current_read_session().roi_values.get(str(pair.mask))
                    yield IndexedRegions(open_index(pair.mask).statistics(pair.region), values, factor)
                    continue
                mask = load_domain_mask(pair, dimensions=dimensions)
                if dimensions == "3d" and dataset_plan.target_spacing is not None:
                    mask = resample_mask(mask, case_spacings[pair.stem], dataset_plan.target_spacing)
                yield mask, factor

        dataset_fingerprint["semantic_scale_diagnostics"] = semantic_scale_diagnostics(
            diagnostic_masks(),
            dimensions=dimensions,
            patch_size=patch_size,
            label_values=label_values,
        )
    write_json(output_dir / "dataset_fingerprint.json", dataset_fingerprint)
    scale_cfg = train_config.instance_scale_normalization
    instance_scale_enabled = detected_task == "instance_friendly" and scale_cfg.enabled
    train_instance_sizes: dict[str, float] = {}
    val_instance_sizes: dict[str, float] = {}
    training_scale_estimates: list[InstanceSizeEstimate] = []
    validation_scale_estimates: list[InstanceSizeEstimate] = []
    fallback_instance_size: float | None = None
    repaired_instance_components = geometry.annotation_diagnostics["repaired_components"]
    if instance_scale_enabled:
        for split_pairs_, destination, estimates, seed_offset in (
            (train_pairs, train_instance_sizes, training_scale_estimates, 0),
            (val_pairs, val_instance_sizes, validation_scale_estimates, 100_000),
        ):
            for pair in split_pairs_:
                check_cancel()
                estimate, _ = geometry.instance_estimates[(pair.stem, pair.region)]
                if estimate is not None:
                    destination[pair.stem] = estimate.median_diameter_px
                    estimates.append(estimate)
                    logger.info(
                        "Instance size split=%s image=%s sampled=%s available=%s median_diameter_px=%.3f",
                        "training" if seed_offset == 0 else "validation",
                        pair.image.name,
                        estimate.sampled_instances,
                        estimate.available_instances,
                        estimate.median_diameter_px,
                    )
                else:
                    logger.warning(
                        "No valid instances for scale estimation split=%s image=%s; training median fallback will be used",
                        "training" if seed_offset == 0 else "validation",
                        pair.image.name,
                    )
        if not training_scale_estimates:
            raise DatasetError(
                "Instance scale normalization could not measure any valid training instances; "
                "check masks or disable border exclusion"
            )
        scale_reference = geometry.instance_scale
        assert scale_reference is not None
        fallback_instance_size = scale_reference["raw_p50"]
        target_diameter = scale_reference["target_object_size"]
        training_nominal_scale = scale_reference["nominal_scale"]
        achieved_diameter = scale_reference["model_space_p50"]
        dataset_statistics = {
            "instance_scale_statistics": {
                "mode": scale_cfg.mode,
                "size_unit": "physical" if dimensions == "3d" else "pixels",
                "reference": "pre_cleanup_local_median",
                "training": aggregate_instance_statistics(training_scale_estimates),
                "validation": aggregate_instance_statistics(validation_scale_estimates),
                "training_images_without_valid_instances": len(train_pairs) - len(train_instance_sizes),
                "validation_images_without_valid_instances": len(val_pairs) - len(val_instance_sizes),
                "disconnected_instance_components_relabelled": repaired_instance_components,
                **scale_reference,
                "canonical_scale": dict.fromkeys(("median", "minimum", "maximum"), training_nominal_scale),
            }
        }
        write_json(output_dir / "dataset_statistics.json", dataset_statistics)
        logger.info(
            "Instance scale normalization enabled: target_diameter_px=%.3f training_median_px=%.3f "
            "mode=%s jitter=%s effective_scale=[%.3f, %.3f]",
            target_diameter,
            fallback_instance_size,
            scale_cfg.mode,
            scale_cfg.training_scale_jitter,
            scale_cfg.min_effective_scale,
            scale_cfg.max_effective_scale,
        )
    accumulation_steps = math.ceil(train_config.effective_batch_size / microbatch_size)
    resolved_effective_batch = microbatch_size * accumulation_steps
    steps_per_epoch = resolve_steps_per_epoch(
        train_config, geometry.architecture.name, len(train_pairs), resolved_effective_batch
    )
    if source_model is not None:
        backbone_learning_rate, adapted_learning_rate = resolve_finetune_learning_rates(source_model.base_learning_rate)
        learning_rate = backbone_learning_rate
    else:
        learning_rate = (
            default_learning_rate(train_config.optimizer, geometry.architecture)
            if train_config.learning_rate == AUTO
            else float(train_config.learning_rate)
        )
        backbone_learning_rate = learning_rate
        adapted_learning_rate = None
    base_learning_rate = source_model.base_learning_rate if source_model is not None else learning_rate
    foreground_oversampling = (
        True if train_config.foreground_oversampling == AUTO else bool(train_config.foreground_oversampling)
    )
    foreground_probability = (
        default_foreground_probability(detected_task, train_config.architecture)
        if train_config.foreground_probability == AUTO
        else float(train_config.foreground_probability)
    )
    augmentation_profile = (
        default_augmentation_profile(train_config.architecture, device)
        if train_config.augmentation_profile == AUTO
        else train_config.augmentation_profile
    )
    mixed_precision = default_mixed_precision(train_config.mixed_precision, device)
    training_dtype = _training_dtype(mixed_precision, device)
    if mixed_precision and training_dtype == torch.float32:
        logger.warning("Native BF16 is unavailable on %s; using FP32 to avoid FP16 activation overflow", device)
    mixed_precision = training_dtype != torch.float32
    logger.info("Training precision=%s", str(training_dtype).removeprefix("torch."))
    progress_update_interval = (
        default_progress_update_interval(device)
        if train_config.progress_update_interval == AUTO
        else int(train_config.progress_update_interval)
    )
    log_update_interval = (
        default_log_update_interval(device)
        if train_config.log_update_interval == AUTO
        else int(train_config.log_update_interval)
    )
    effective_loss_weights, target_sparsity = _resolve_loss_weights(
        train_config, train_pairs, detected_task, dimensions
    )
    logger.info("loss_weights=%s target_sparsity=%s", effective_loss_weights, target_sparsity)

    arch = geometry.architecture
    model = build_unet(arch).to(device)
    finetune_report: FineTuneReport | None = None
    adapted_parameter_names: set[str] = set()
    if source_model is not None:
        finetune_report, adapted_parameter_names = initialize_finetune_model(
            model,
            source_model,
            target_task=detected_task,
            target_label_values=label_values,
            backbone_learning_rate=backbone_learning_rate,
            adapted_learning_rate=cast(float, adapted_learning_rate),
        )
        logger.info(
            "Initialized fine-tuning from %s: input=%s output=%s adapted=%s reinitialized=%s",
            source_model.checkpoint_path,
            finetune_report.input_adaptation,
            finetune_report.output_adaptation,
            finetune_report.adapted_tensors,
            finetune_report.reinitialized_tensors,
        )

    if checkpoint is not None:
        compatible = (not adapted_parameter_names and checkpoint["task"] == detected_task
                      and (detected_task != "multiclass_semantic" or checkpoint["model_config"].get("label_values") == list(label_values))
                      and all(name in checkpoint["state_dict"] and t.shape == checkpoint["state_dict"][name].shape
                              for name, t in model.state_dict().items()))
        if compatible:
            model.load_state_dict(checkpoint["state_dict"])
            original = checkpoint["model_config"]["training"]
            backbone_learning_rate = original.get("backbone_learning_rate", base_learning_rate)
            learning_rate = backbone_learning_rate
            train_config.epochs = run.total
            emit_plan("training_resumed", message=f"Continuing from {run.selected['kind']} epoch {run.start}/{run.previous['epochs']}.")
        else:
            previous_best = run.previous["checkpoints"].get("best")
            if run.selected["kind"] != "best" and previous_best and (run.parent / previous_best["weights"]).is_file():
                source_model = resolve_source_model(run.parent / previous_best["weights"])
                finetune_report, adapted_parameter_names = initialize_finetune_model(
                    model, source_model, target_task=detected_task, target_label_values=label_values,
                    backbone_learning_rate=backbone_learning_rate, adapted_learning_rate=cast(float, adapted_learning_rate))
            run.use_fine_tuning()
            checkpoint = None
            emit_plan("warning", message="Network or label mapping changed. Using fine-tuning weights and a fresh optimizer.")

    resolved_context_policy = geometry.context_policy
    resolved_context_spacing = geometry.context_spacing
    train_dataset = make_dataset(
        train_pairs,
        detected_task,
        label_values=label_values,
        normalization=train_config.normalization,
        profile=augmentation_profile,
        patch_size=patch_size,
        foreground_oversampling=foreground_oversampling,
        foreground_probability=foreground_probability,
        augmentation_overrides=train_config.augmentation,
        training=True,
        dimensions=dimensions,
        seed=train_config.seed,
        instance_sizes=train_instance_sizes,
        fallback_instance_size=fallback_instance_size,
        context_slices=resolved_context_slices,
        context_stride_policy=resolved_context_policy,
        context_stride=train_config.context.stride,
        context_target_spacing=resolved_context_spacing,
        case_spacings=case_spacings,
        target_spacing=dataset_plan.target_spacing,
        sample_count=steps_per_epoch * microbatch_size * accumulation_steps,
        max_empty_plane_fraction=train_config.max_empty_plane_fraction,
        empty_patch_fraction=train_config.empty_patch_fraction,
        defer_photometric=device.type == "cuda",
        defer_spatial=device.type == "cuda",
    )
    logger.info(
        "Image augmentation backend=%s; foreground/boundary targets=%s; label geometry and exact distances=cpu; num_workers=%s",
        "cuda" if train_dataset.defer_spatial else "cpu",
        "cuda" if train_dataset.defer_spatial else "cpu",
        train_config.num_workers,
    )
    train_dataset.augmentation.skip_empty_patches = train_config.skip_empty_patches
    train_dataset.augmentation.empty_patch_max_retries = train_config.empty_patch_max_retries
    train_dataset.augmentation.include_empty_patches_after_max_retries = (
        train_config.include_empty_patches_after_max_retries and not train_config.skip_empty_patches
    )
    train_dataset.augmentation.max_padding_ratio = train_config.max_padding_ratio
    if instance_scale_enabled or dimensions == "3d":
        train_dataset.augmentation.training_scale_jitter = scale_cfg.training_scale_jitter
        train_dataset.augmentation.jitter_distribution = scale_cfg.jitter_distribution
        train_dataset.augmentation.aggressive_scale_jitter = scale_cfg.aggressive_scale_jitter
        train_dataset.augmentation.aggressive_jitter_probability = scale_cfg.aggressive_jitter_probability
        train_dataset.augmentation.instance_scale_mode = scale_cfg.mode
        train_dataset.augmentation.min_effective_scale = scale_cfg.min_effective_scale
        train_dataset.augmentation.max_effective_scale = scale_cfg.max_effective_scale
        logger.info("Scale augmentation: distribution=%s moderate=%s aggressive=%s aggressive_probability=%.3f",
                    scale_cfg.jitter_distribution, scale_cfg.training_scale_jitter,
                    scale_cfg.aggressive_scale_jitter, scale_cfg.aggressive_jitter_probability)
    if instance_scale_enabled:
        train_dataset.augmentation.instance_scale_enabled = True
        train_dataset.augmentation.nominal_scale = training_nominal_scale
        train_dataset.augmentation.target_object_diameter_px = target_diameter
    train_dataset.semantic_scales = geometry.semantic_scales or {}
    stratified_validation = False
    training_only = not val_pairs
    val_dataset = make_dataset(
        train_pairs if training_only else val_pairs,
        detected_task,
        label_values=label_values,
        normalization=train_config.normalization,
        profile="fast",
        patch_size=patch_size,
        foreground_oversampling=stratified_validation,
        foreground_probability=0.5 if stratified_validation else 0.0,
        augmentation_overrides={},
        training=False,
        dimensions=dimensions,
        seed=train_config.seed + 10_000,
        instance_sizes=train_instance_sizes if training_only else val_instance_sizes,
        fallback_instance_size=achieved_diameter if instance_scale_enabled else None,
        context_slices=resolved_context_slices,
        context_stride_policy=resolved_context_policy,
        context_stride=train_config.context.stride,
        context_target_spacing=resolved_context_spacing,
        case_spacings=case_spacings,
        target_spacing=dataset_plan.target_spacing,
        sample_count=train_config.validation.light_steps * microbatch_size if stratified_validation else None,
    )
    if instance_scale_enabled:
        val_dataset.augmentation.instance_scale_enabled = True
        val_dataset.augmentation.instance_scale_mode = scale_cfg.mode
        val_dataset.augmentation.target_object_diameter_px = achieved_diameter
        val_dataset.augmentation.min_effective_scale = scale_cfg.min_effective_scale
        val_dataset.augmentation.max_effective_scale = scale_cfg.max_effective_scale
    val_dataset.augmentation.max_padding_ratio = train_config.max_padding_ratio
    val_dataset.semantic_scales = geometry.semantic_scales or {}
    validation_data: PlannedValidationDataset | None = None
    if geometry.windows:
        windows = geometry.windows
        by_stem = windows["by_stem"]
        if windows["route"] == "windows":
            train_dataset.use_windows(windows["train"], windows["val"], by_stem)
            val_dataset.use_windows(windows["train"][:max(1, train_config.preview_count)] if training_only
                                    else windows["val"], (), by_stem)
        else:
            val_dataset.use_windows(windows["tiles"], (), by_stem)
    if volumetric and geometry.windows is None and not training_only:
        validation_data = PlannedValidationDataset(
            val_dataset, train_config.validation, microbatch_size, check_cancel=check_cancel, emit=emit_plan,
            path=output_dir / "validation_plan.json",
            resume_path=resume_from.parent / "validation_plan.json" if resume_from is not None else None,
        )
    train_dataset.set_epoch(1)
    resolved_dataset_plan = geometry.to_dict()
    resolved_dataset_plan["data_cache"] = {
        "max_bytes": train_dataset.reader.max_bytes,
        "scope": "shared_run_decoded_sources",
        "training_priority": "epoch_source_requests_per_byte",
        "ties_and_nontraining_reads": "least_recently_used",
    }
    resolved_dataset_plan.update(
        padding_policy={
            "image_padding_mode": "constant_zero",
            "max_padding_ratio_per_side": train_config.max_padding_ratio,
            "spatial_validity": "real_support_only",
            "infeasible_transform_fallback": "bounded_scale_clamp_or_identity_spatial_transform",
        },
        sampling_policy={
            "unit": "eligible_planes" if dimensions in {"2d", "2.5d"} else "volume_patches",
            "max_empty_plane_fraction": train_config.max_empty_plane_fraction,
            "empty_patch_fraction": train_config.empty_patch_fraction,
            "crop_sampling": "cached_random_positions",
            "seed": train_config.seed,
            "epoch_sample_budget": len(train_dataset),
            "pool_size": train_dataset.pool_size,
        },
        epoch_sampling=train_dataset.sampling_summary,
        training_instance_sizes=train_instance_sizes,
        validation_instance_sizes=val_instance_sizes,
        validation_sampling={
            "policy": "fixed_foreground_and_uniform_crops" if stratified_validation else "center_crop",
            "foreground_probability": 0.5 if stratified_validation else 0.0,
            "sample_count": len(val_dataset),
            "jitter": False,
        },
    )
    if validation_data is not None:
        resolved_dataset_plan["validation_sampling"] = validation_data.summary
    write_json(output_dir / "dataset_plan.json", resolved_dataset_plan)
    callbacks.emit(
        "dataset_summary",
        message=f"{dimensions} training: using {len(train_pairs)} training sources, {len(val_pairs)} validation domains, and {train_dataset.pool_size} eligible training entries.",
        training_source_count=len(train_pairs),
        validation_source_count=len(val_pairs),
        pool_size=train_dataset.pool_size,
        epoch_sample_budget=len(train_dataset),
        dataset_plan_path=str(output_dir / "dataset_plan.json"),
        source_counts={
            split: {
                kind: sum(
                    record.get("source_kind") == kind and record.get("requested_split") == split
                    for record in geometry.records
                )
                for kind in ("image_2d", "singleton_stack", "volume")
            }
            for split in ("train", "val")
        },
        validation_pool_size=len(validation_data) if validation_data is not None else len(val_dataset),
        light_validation_sample_budget=len(validation_data) if validation_data is not None
        else min(len(val_dataset), train_config.validation.light_steps * microbatch_size),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=microbatch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_spatial_samples if train_dataset.defer_spatial else None,
    )
    prefetch_enabled = train_config.batch_prefetch is True or (
        train_config.batch_prefetch == AUTO and device.type == "cuda" and dimensions == "2d"
    )
    train_config.batch_prefetch = prefetch_enabled and train_config.num_workers == 0
    train_batches: Iterable[Any] = train_loader
    if train_config.batch_prefetch:
        prefetcher = BatchPrefetcher(train_loader, read_session=current_read_session())
        runtime["batch_prefetcher"] = prefetcher
        train_batches = prefetcher
    val_loader = DataLoader(
        validation_data if validation_data is not None else val_dataset,
        batch_size=microbatch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(train_config.seed + 10_000) if volumetric else None,
    )
    optimizer_cls = torch.optim.AdamW if train_config.optimizer == "adamw" else torch.optim.Adam
    if checkpoint is not None and checkpoint.get("parameter_groups"):
        parameters = dict(model.named_parameters())
        groups = [{"params": [parameters[n] for n in names], "lr": backbone_learning_rate}
                  for names in checkpoint["parameter_groups"]]
        optimizer = optimizer_cls(groups, weight_decay=train_config.weight_decay)
    elif adapted_parameter_names:
        adapted_parameters = [
            parameter for name, parameter in model.named_parameters() if name in adapted_parameter_names
        ]
        backbone_parameters = [
            parameter for name, parameter in model.named_parameters() if name not in adapted_parameter_names
        ]
        optimizer = optimizer_cls(
            [
                {"params": backbone_parameters, "lr": backbone_learning_rate, "group": "backbone"},
                {
                    "params": adapted_parameters,
                    "lr": cast(float, adapted_learning_rate),
                    "group": "adapted_layers",
                },
            ],
            weight_decay=train_config.weight_decay,
        )
    else:
        optimizer = optimizer_cls(
            [{"params": list(model.parameters()), "lr": backbone_learning_rate, "group": "backbone"}],
            weight_decay=train_config.weight_decay,
        )
    total_steps = steps_per_epoch * train_config.epochs
    lr_scheduler = LearningRateScheduler(
        optimizer, train_config.lr_scheduler, total_steps=total_steps, total_epochs=train_config.epochs
    )
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=training_dtype == torch.float16)
    except AttributeError:  # pragma: no cover - older torch fallback
        scaler = torch.cuda.amp.GradScaler(enabled=training_dtype == torch.float16)
    model_config = model_folder_config(
        train_config,
        detected_task,
        arch,
        input_axes=("czyx" if source_input_channels > 1 else "zyx")
        if dimensions in {"3d", "2.5d"}
        else ("cyx" if source_input_channels > 1 else "yx"),
        output_axes="zyx" if dimensions in {"3d", "2.5d"} else "yx",
        label_values=label_values,
    )
    model_config["training"].update(
        {
            "resolved_device": device.type,
            "patch_size": list(patch_size),
            "preferred_patch_size": list(preferred_patch),
            "isotropic_reference_patch_size": list(geometry.reference_patch),
            "batch_size": batch_size,
            "data_cache_mb": train_dataset.reader.max_bytes / 1024**2,
            "microbatch_size": microbatch_size,
            "accumulation_steps": accumulation_steps,
            "effective_batch_size": resolved_effective_batch,
            "steps_per_epoch": steps_per_epoch,
            "learning_rate": learning_rate,
            "base_learning_rate": base_learning_rate,
            "learning_rate_provenance": source_model.learning_rate_provenance
            if source_model
            else "scratch_initial_learning_rate",
            "starting_point": "continuation" if checkpoint is not None else "fine_tune" if source_model is not None else "scratch",
            "source_model": str(source_model.requested_path) if source_model is not None else None,
            "source_checkpoint": str(source_model.checkpoint_path) if source_model is not None else None,
            "source_learning_rate": source_model.learning_rate if source_model is not None else None,
            "backbone_learning_rate": backbone_learning_rate,
            "adapted_layers_learning_rate": (
                finetune_report.adapted_layers_learning_rate if finetune_report is not None else None
            ),
            "fine_tuning_initialization": finetune_report.to_dict() if finetune_report is not None else None,
            "model_normalization": train_config.model_normalization,
            "foreground_oversampling": foreground_oversampling,
            "foreground_probability": foreground_probability,
            "skip_empty_images": train_config.skip_empty_images,
            "skip_empty_patches": train_config.skip_empty_patches,
            "empty_patch_fraction": 0.05 if train_dataset.empty_patch_fraction == AUTO else train_dataset.empty_patch_fraction,
            "empty_patch_max_retries": train_config.empty_patch_max_retries,
            "include_empty_patches_after_max_retries": train_config.include_empty_patches_after_max_retries,
            "empty_training_images": len(empty_train_pairs),
            "empty_validation_images": len(empty_val_pairs),
            "augmentation_profile": augmentation_profile,
            "mixed_precision": mixed_precision,
            "resolved_precision": str(training_dtype).removeprefix("torch."),
            "deep_supervision": deep_supervision,
            "effective_loss_weights": effective_loss_weights,
            "target_sparsity": target_sparsity,
            "lr_scheduler": lr_scheduler.config_dict(),
            "task": detected_task,
            "axes": model_config["input_axes"],
            "device": str(device),
            "input_channels": source_input_channels,
            "output_classes": output_channels,
            "context_slices": resolved_context_slices,
            "context": {
                "stride_policy": resolved_context_policy,
                "stride": train_config.context.stride,
                "spacing": resolved_context_spacing,
            },
            "spacing": {
                **asdict(train_config.spacing),
                "target_spacing": dataset_plan.target_spacing,
            },
            "progress_update_interval": progress_update_interval,
            "log_update_interval": log_update_interval,
            "augmentation": asdict(train_dataset.augmentation),
            "instance_scale_normalization": {**asdict(scale_cfg), "enabled": instance_scale_enabled},
            "target_object_size": target_diameter if instance_scale_enabled else None,
            "dataset_plan_path": str(output_dir / "dataset_plan.json"),
        }
    )
    if volumetric or detected_task == "instance_friendly":
        model_config["validation_selection"] = {
            "version": 1,
            "scope": "full_images" if not volumetric and train_config.validation.mode == "full"
                     and train_config.validation.full_every else "regular_patches", "direction": "maximize",
            "metric": {"binary_semantic": "dice", "multiclass_semantic": "mean_dice",
                       "instance_friendly": "panoptic_quality"}[detected_task],
        }
        if detected_task == "instance_friendly":
            model_config["validation_selection"].update(
                matching_iou_threshold=0.5, tie_breaker="minimum_regular_validation_loss",
                reconstruction_candidates=reconstruction_candidates(train_config.postprocessing,
                                                   train_config.validation.reconstruction_candidates))
    model_metadata = {
        "format_version": 1,
        "architecture": arch.name,
        "preset_reference_memory_gb": arch.reference_memory_gb,
        "base_learning_rate": base_learning_rate,
        "source_learning_rate": source_model.learning_rate if source_model else None,
        "backbone_learning_rate": backbone_learning_rate,
        "output_channels": (
            ["foreground", "boundary", "distance"] if detected_task == "instance_friendly" else ["logits"]
        ),
        "dataset_fingerprint_path": str(output_dir / "dataset_fingerprint.json"),
        "dataset_plan": dataset_plan.to_dict(),
        "semantic_scale_diagnostics": dataset_fingerprint.get("semantic_scale_diagnostics"),
        "resolved_context": {
            "stride_policy": resolved_context_policy,
            "target_spacing": resolved_context_spacing,
        },
        "runtime_plan": {
            "microbatch_size": microbatch_size,
            "accumulation_steps": accumulation_steps,
            "effective_batch_size": resolved_effective_batch,
            "memory": memory_plan.to_dict(),
        },
        "fine_tuning_initialization": finetune_report.to_dict() if finetune_report is not None else None,
        "instance_scale": (
            {
                "mode": scale_cfg.mode,
                "target_object_size": target_diameter,
                "reference_spacing": min(dataset_plan.target_spacing) if dimensions == "3d" and dataset_plan.target_spacing else None,
                "diameter_reference": "isotropic_preset_finest_spacing" if dimensions == "3d" and scale_cfg.mode == "downsample_only" else "patch_extent",
                "size_unit": "physical" if dimensions == "3d" else "pixels",
                "measure": scale_cfg.object_size_measure,
                "training_size_summary": {
                    "distribution": "per_source_median_diameters",
                    "median": achieved_diameter,
                    "p20": training_nominal_scale * float(np.percentile([e.median_diameter_px for e in training_scale_estimates], 20)),
                    "p80": training_nominal_scale * float(np.percentile([e.median_diameter_px for e in training_scale_estimates], 80)),
                },
            }
            if instance_scale_enabled
            else None
        ),
    }
    if instance_scale_enabled:
        model_metadata["instance_scale"].update(scale_reference)
        model_config["instance_scale"] = dict(model_metadata["instance_scale"])
    if geometry.semantic_boxes:
        model_config["semantic_boxes"] = model_metadata["semantic_boxes"] = geometry.semantic_boxes
    if geometry.calibration:
        model_config["calibration"] = model_metadata["calibration"] = geometry.calibration
    write_json(output_dir / "config.json", model_config)
    write_json(output_dir / "model_metadata.json", model_metadata)
    resumed = None
    if resume_from is not None:
        resumed = _restore_completed_epoch(resume_from, model, optimizer, lr_scheduler, model_config, output_dir)
        logger.info("Resuming completed epoch %s; augmentation RNG restored=%s", resumed["epoch"], resumed["rng_restored"])
    if checkpoint is not None:
        state = checkpoint.get("optimizer_state_dict") if run.selected["restore"] else None
        if state:
            optimizer.load_state_dict(state)
            exact = lr_scheduler.continue_from(checkpoint["scheduler_state_dict"], run.total - run.start,
                                               steps_per_epoch, run.validation_changed)
            if checkpoint.get("scaler") and scaler.is_enabled():
                scaler.load_state_dict(checkpoint["scaler"])
            rng = checkpoint.get("rng_state", {})
            if rng:
                random.setstate(rng["python"])
                np.random.set_state(rng["numpy"])
                torch.set_rng_state(rng["torch"])
                if device.type == "cuda" and rng.get("cuda") and len(rng["cuda"]) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all(rng["cuda"])
            emit_plan("training_resumed", message="Restored optimizer and " +
                      ("original LR schedule." if exact else "replanned remaining LR schedule from current rates."))
        else:
            emit_plan("warning", message="Weights restored; checkpoint has no optimizer state. Starting a new optimizer.")
    full_history: list[dict[str, Any]] = []
    if volumetric and validation_data is not None:
        state_path = output_dir / "validation_state.json"
        state = json.loads(state_path.read_text()) if resumed and state_path.exists() else {}
        interval = int(train_config.validation.full_every or 0)
        if state and state.get("interval") != interval:
            raise TrainingError("Cannot resume: full-validation interval differs from its scheduling state")
        full_schedule = FullValidationSchedule(interval, control, emit_plan, next_epoch=state.get("next_epoch"))
        runtime["full_validation_schedule"] = full_schedule
        if resumed and (output_dir / "full_validation_metrics.json").exists():
            full_history = json.loads((output_dir / "full_validation_metrics.json").read_text())["history"]
        full_schedule.event("ready", supported=True, next_epoch=full_schedule.next_epoch,
                            message="Full validation is available on request; regular validation runs every epoch.")
    callbacks.emit(
        "training_plan",
        message="UNet training plan resolved",
        starting_point="continuation" if checkpoint is not None else "fine_tune" if source_model is not None else "scratch",
        source_model=str(source_model.requested_path) if source_model is not None else None,
        source_architecture=source_model.architecture.name if source_model is not None else None,
        architecture=arch.name,
        source_input_channels=source_model.architecture.input_channels if source_model is not None else None,
        target_input_channels=arch.input_channels,
        source_output_channels=source_model.architecture.output_channels if source_model is not None else None,
        target_output_channels=arch.output_channels,
        input_adaptation=finetune_report.input_adaptation if finetune_report is not None else None,
        output_adaptation=finetune_report.output_adaptation if finetune_report is not None else None,
        source_learning_rate=source_model.learning_rate if source_model is not None else None,
        backbone_learning_rate=backbone_learning_rate,
        base_learning_rate=base_learning_rate,
        learning_rate_provenance=source_model.learning_rate_provenance
        if source_model
        else "scratch_initial_learning_rate",
        dataset_plan_path=str(output_dir / "dataset_plan.json"),
        config_path=str(output_dir / "config.json"),
        max_padding_ratio=train_config.max_padding_ratio,
        max_empty_plane_fraction=train_config.max_empty_plane_fraction,
        empty_patch_fraction=train_config.empty_patch_fraction,
        adapted_layers_learning_rate=(
            finetune_report.adapted_layers_learning_rate if finetune_report is not None else None
        ),
        dimensions=dimensions,
        patch_size=list(patch_size),
        preferred_patch_size=list(preferred_patch),
        context_slices=resolved_context_slices if dimensions == "2.5d" else None,
        context_stride_policy=resolved_context_policy if dimensions == "2.5d" else None,
        deep_supervision=deep_supervision,
        microbatch_size=microbatch_size,
        accumulation_steps=accumulation_steps,
        effective_batch_size=resolved_effective_batch,
        memory_plan=memory_plan.to_dict(),
        steps_per_epoch=steps_per_epoch,
        augmentation_profile=augmentation_profile,
        resolved_precision=str(training_dtype).removeprefix("torch."),
    )

    history: list[dict[str, Any]] = resumed["history"] if resumed else []
    best_score = resumed["best_score"] if resumed else -float("inf")
    best_loss = resumed["best_loss"] if resumed else float("inf")
    instance_target_cache: dict = {}
    full_validation_best = resumed["full_validation_best"] if resumed else -float("inf")
    full_validation_bad = resumed["full_validation_bad"] if resumed else 0
    global_step = resumed["step"] if resumed else 0
    first_epoch = resumed["epoch"] + 1 if resumed else 1
    if resumed:
        callbacks.emit("training_resumed", message=f"Resuming at epoch {first_epoch}/{train_config.epochs}",
                       epoch=resumed["epoch"], step=global_step, checkpoint_path=str(resume_from),
                       learning_rate=lr_scheduler.current_lr, augmentation_rng_restored=resumed["rng_restored"])
    latest_preview_path: str | None = None
    def validate_epoch(epoch, train_loss_means, baseline=False):
        nonlocal full_validation_best, full_validation_bad
        full_request = None
        anchors: list[PreviewAnchor] = []
        patch_reconstruction = None
        if training_only:
            return dict(epoch=epoch, train_losses=train_loss_means, val_losses={}, val_metrics={}), None, False, [], None, {}, False
        if validation_data is not None:
            check_cancel()
            assert full_schedule is not None
            full_request = None if baseline else full_schedule.boundary(epoch)
            losses_mean, metrics_mean, anchors = regular_validation(
                model, val_loader, validation_data, device, epoch, weights=effective_loss_weights,
                focal_gamma=train_config.focal_gamma, focal_alpha=train_config.focal_alpha,
                preview_count=train_config.preview_count, progress_interval=progress_update_interval,
                emit=emit_plan, check_cancel=check_cancel, dtype=training_dtype,
                postprocessing=train_config.postprocessing, target_cache=instance_target_cache,
            )
            patch_reconstruction = validation_data.validation_reconstruction
        else:
            model.eval()
            val_losses: list[dict[str, float]] = []
            val_metrics: list[dict[str, float]] = []
            instance = (InstancePQAccumulator(train_config.postprocessing,
                        train_config.validation.reconstruction_candidates, instance_target_cache, check_cancel)
                        if detected_task == "instance_friendly" else None)
            validated_samples = 0
            semantic = SemanticDice() if detected_task == "multiclass_semantic" else None
            with torch.inference_mode():
                for val_step, (images, target_batch) in enumerate(val_loader):
                    if geometry.windows is None and val_step >= train_config.validation.light_steps:
                        break
                    images = images.to(device, non_blocking=True)
                    cpu_validity = target_batch.get("valid") if isinstance(target_batch, dict) else None
                    cpu_instances = target_batch.get("instances") if isinstance(target_batch, dict) else None
                    target_batch = _move_target(target_batch, device)
                    logits = model(images)
                    loss, components = compute_loss(
                        detected_task,
                        logits,
                        target_batch,
                        effective_loss_weights,
                        focal_gamma=train_config.focal_gamma,
                        focal_alpha=train_config.focal_alpha,
                        cpu_validity=cpu_validity,
                    )
                    losses = _tensor_losses_to_float(
                        {**components, "total_loss": loss}, context=f"validation loss at epoch {epoch}, batch {val_step + 1}"
                    )
                    val_losses.append(losses)
                    if instance is not None:
                        assert cpu_instances is not None
                        samples = list(range(validated_samples, validated_samples + images.shape[0]))
                        sources = [val_dataset.pairs[val_dataset.items[index][0]] for index in samples]
                        instance.update_batch(logits, cpu_instances, [source.stem for source in sources],
                                              [("patch", index) for index in samples], cpu_validity)
                        validated_samples += images.shape[0]
                    elif semantic is not None:
                        semantic.update(primary_logits(logits), target_batch["semantic"], cpu_validity.to(device) if cpu_validity is not None else None)
                    else:
                        val_metrics.append(compute_metrics(detected_task, logits, target_batch))
            losses_mean = _mean_dict(val_losses)
            if instance is not None:
                patch_reconstruction = instance.result()
                metrics_mean = {"panoptic_quality": patch_reconstruction["panoptic_quality"]}
            else:
                metrics_mean = semantic.result() if semantic is not None else _mean_dict(val_metrics)

        epoch_record: dict[str, Any] = {
            "epoch": epoch,
            "train_losses": train_loss_means,
            "val_losses": losses_mean,
            "val_metrics": metrics_mean,
        }
        light_score = primary_metric(detected_task, epoch_record["val_metrics"])
        if patch_reconstruction is not None:
            epoch_record["validation_reconstruction"] = patch_reconstruction
        if full_schedule is not None:
            epoch_record["validation_schedule"] = full_schedule.state_dict()
        run_full_validation = geometry.windows is None and not volumetric and train_config.validation.mode == "full" and bool(train_config.validation.full_every) and (
            baseline or epoch % int(train_config.validation.full_every or 1) == 0 or epoch == train_config.epochs
        )
        if run_full_validation:
            full_metrics = _full_volume_validation(
                model,
                val_pairs,
                task=detected_task,
                dimensions=dimensions,
                device=device,
                patch_size=patch_size,
                normalization=train_config.normalization,
                context_slices=resolved_context_slices,
                context_policy=resolved_context_policy,
                context_fixed_stride=train_config.context.stride,
                context_target_spacing=resolved_context_spacing,
                case_spacings=case_spacings,
                target_spacing=dataset_plan.target_spacing,
                instance_sizes=val_instance_sizes,
                target_object_size=achieved_diameter if instance_scale_enabled else None,
                semantic_scales=geometry.semantic_scales,
                label_values=label_values,
                min_scale=scale_cfg.min_effective_scale,
                max_scale=scale_cfg.max_effective_scale,
                scale_mode=scale_cfg.mode,
                check_cancel=check_cancel,
                tile_batch_size=min(8, microbatch_size) if device.type == "cuda" and dimensions == "2d" else 1,
                postprocessing=train_config.postprocessing,
                candidate_count=train_config.validation.reconstruction_candidates, target_cache=instance_target_cache,
            )
            epoch_record["full_validation"] = full_metrics
            score = float(full_metrics["panoptic_quality"] if detected_task == "instance_friendly" else full_metrics["mean_dice"])
            logger.info("epoch=%s full_validation=%s reconstruction=%s", epoch, score,
                        full_metrics.get("reconstruction", {}).get("postprocessing"))
            if score > full_validation_best:
                full_validation_best = score
                full_validation_bad = 0
            else:
                full_validation_bad += 1
        else:
            score = light_score
        selector_update = bool(geometry.windows) or volumetric or train_config.validation.mode == "light" or run_full_validation or not train_config.validation.full_every
        if detected_task == "instance_friendly" or volumetric:
            epoch_record["validation_selection"] = {**model_config["validation_selection"],
                "evaluated": selector_update, "value": score if selector_update else None,
                "regular_validation_loss": float(losses_mean["total_loss"])}
        return epoch_record, score, selector_update, anchors, full_request, losses_mean, run_full_validation

    if checkpoint is not None:
        first_epoch = run.start + 1
        global_step = run.start * steps_per_epoch
    if checkpoint is not None and not training_only:
        record = checkpoint["metrics"]
        if run.validation_changed or run.selected.get("score") is None:
            record, best_score, _, _, _, _, _ = validate_epoch(run.start, {}, baseline=True)
            emit_plan("validation", message=f"Scored starting weights on the current validation set: {best_score:.5f}.")
            if lr_scheduler.type == "plateau":
                lr_scheduler.best_score = best_score
        else:
            best_score = run.selected["score"]
        best_loss = float(record["val_losses"]["total_loss"])
        reconstruction = record.get("full_validation", {}).get("reconstruction") or record.get("validation_reconstruction")
        if reconstruction and detected_task == "instance_friendly":
            model_config["postprocessing"] = reconstruction["postprocessing"]
            write_json(output_dir / "config.json", model_config)
        path = output_dir / "weights_best.pt"
        _save_checkpoint(path, model, optimizer, lr_scheduler, run.start, detected_task, arch, record, model_config, scaler)
        _atomic_copy(path, output_dir / "model.pt")
        run.checkpoint("best", run.start, path, path, best_score)
        del checkpoint
    for epoch in range(first_epoch, train_config.epochs + 1):
        active_training.update(epoch=epoch, step=global_step)
        check_cancel()
        train_dataset.set_epoch(epoch)
        write_json(
            output_dir / "sampling" / f"epoch_{epoch:04d}.json",
            {"epoch": epoch, "sources": train_dataset.sampling_summary},
        )
        model.train()
        epoch_loss_sums: dict[str, torch.Tensor] = {}
        epoch_loss_count = 0
        log_loss_sums: dict[str, torch.Tensor] = {}
        log_loss_count = 0
        update_losses: list[torch.Tensor] = []
        optimizer.zero_grad(set_to_none=True)
        for microstep, (images, target_batch) in enumerate(train_batches, start=1):
            if full_schedule is not None:
                check_cancel()
            if callbacks.cancel_requested():
                return _cancel_training(
                    callbacks,
                    output_dir,
                    model,
                    optimizer,
                    lr_scheduler,
                    epoch,
                    global_step,
                    detected_task,
                    arch,
                    model_config,
                )
            cutout_mask = target_batch.pop("cutout_mask", None) if isinstance(target_batch, dict) else None
            images = (
                images.materialize(device)
                if isinstance(images, SpatialImageBatch)
                else images.to(device, non_blocking=True)
            )
            cpu_validity = target_batch.get("valid") if isinstance(target_batch, dict) else None
            target_batch = _move_target(target_batch, device)
            if train_dataset.defer_spatial:
                assert isinstance(target_batch, dict)
                target_batch = complete_device_targets(detected_task, target_batch, label_values)
            if train_dataset.defer_photometric:
                valid = target_batch.get("valid") if isinstance(target_batch, dict) else None
                images = apply_tensor_photometric_augmentation(images, valid, train_dataset.augmentation)
            if cutout_mask is not None:
                images = images.masked_fill(cutout_mask.to(device, non_blocking=True), 0.0)
            with autocast_context(device, training_dtype):
                logits = model(images)
                loss, components = compute_loss(
                    detected_task,
                    logits,
                    target_batch,
                    effective_loss_weights,
                    focal_gamma=train_config.focal_gamma,
                    focal_alpha=train_config.focal_alpha,
                    cpu_validity=cpu_validity,
                )
            scaler.scale(loss / accumulation_steps).backward()
            update_losses.append(loss.detach())

            scalar_losses = {**components, "total_loss": loss.detach()}
            _accumulate_tensor_losses(epoch_loss_sums, scalar_losses)
            _accumulate_tensor_losses(log_loss_sums, scalar_losses)
            epoch_loss_count += 1
            log_loss_count += 1

            if microstep % accumulation_steps != 0:
                continue
            scaler.unscale_(optimizer)
            _check_optimizer_update(model, update_losses, epoch=epoch, step=global_step + 1)
            update_losses.clear()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            active_training["step"] = global_step
            lr_scheduler.step_batch()

            should_log_step = global_step % log_update_interval == 0
            should_emit_step = bool(callbacks.callbacks) and (
                global_step == 1 or global_step == total_steps or global_step % progress_update_interval == 0
            )
            if should_log_step or should_emit_step:
                reported_losses = _tensor_losses_to_float(_mean_tensor_losses(log_loss_sums, log_loss_count))
                log_loss_sums.clear()
                log_loss_count = 0
            if should_log_step:
                logger.info(
                    "step=%s/%s epoch=%s train=%s",
                    global_step,
                    total_steps,
                    epoch,
                    reported_losses,
                )

            if should_emit_step and not callbacks.emit(
                "progress",
                message=f"UNet training epoch {epoch}/{train_config.epochs}",
                current=global_step,
                maximum=total_steps,
                epoch=epoch,
                step=global_step,
                total_epochs=train_config.epochs,
                total_steps=total_steps,
                learning_rate=lr_scheduler.current_lr,
                losses={f"train/{key}": value for key, value in reported_losses.items()},
                metrics={},
            ):
                return _cancel_training(
                    callbacks,
                    output_dir,
                    model,
                    optimizer,
                    lr_scheduler,
                    epoch,
                    global_step,
                    detected_task,
                    arch,
                    model_config,
                )

        train_loss_means = _tensor_losses_to_float(_mean_tensor_losses(epoch_loss_sums, epoch_loss_count))

        _save_checkpoint(
            output_dir / "weights_pending.pt", model, optimizer, lr_scheduler, epoch,
            detected_task, arch,
            {"epoch": epoch, "train_losses": train_loss_means, "validation_pending": True},
            model_config,
        )

        try:
            epoch_record, score, selector_update, anchors, full_request, losses_mean, run_full_validation = validate_epoch(epoch, train_loss_means)
        except Exception:
            if not (output_dir / "weights_last.pt").exists():
                _atomic_copy(output_dir / "weights_pending.pt", output_dir / "weights_last.pt")
            raise
        patch_reconstruction = epoch_record.get("validation_reconstruction")
        lr_scheduler.step_epoch(score if selector_update else None)
        epoch_record["learning_rate"] = lr_scheduler.current_lr
        history.append(epoch_record)
        logger.info(
            "epoch=%s train=%s val=%s metrics=%s",
            epoch,
            epoch_record["train_losses"],
            epoch_record["val_losses"],
            epoch_record["val_metrics"],
        )
        last_existed = (output_dir / "weights_last.pt").exists()
        _save_checkpoint(
            output_dir / "weights_last.pt", model, optimizer, lr_scheduler, epoch,
            detected_task, arch, epoch_record, model_config, scaler,
        )
        if run:
            path = output_dir / "weights_last.pt"
            run.checkpoint("last", epoch, path, path, score if selector_update else None)
        improved = selector_update and score > best_score
        best_written = selector_update and _better_checkpoint(detected_task, score, float(losses_mean["total_loss"]),
                                                               best_score, best_loss)
        best_existed = (output_dir / "weights_best.pt").exists()
        if best_written:
            best_score = score
            best_loss = float(losses_mean["total_loss"])
            _save_checkpoint(
                output_dir / "weights_best.pt", model, optimizer, lr_scheduler, epoch,
                detected_task, arch, epoch_record, model_config, scaler,
            )
            if run:
                path = output_dir / "weights_best.pt"
                run.checkpoint("best", epoch, path, path, score)

            _atomic_copy(output_dir / "weights_best.pt", output_dir / "model.pt")
            if detected_task == "instance_friendly":
                reconstruction = epoch_record.get("full_validation", {}).get("reconstruction") or patch_reconstruction
                assert reconstruction is not None
                model_config["postprocessing"] = reconstruction["postprocessing"]
                write_json(output_dir / "config.json", model_config)
        write_json(
            output_dir / "metrics.json",
            {"history": history, "best_score": best_score if math.isfinite(best_score) else None},
        )
        (output_dir / "weights_pending.pt").unlink(missing_ok=True)
        if full_schedule is not None:
            write_json(output_dir / "validation_state.json", {"epoch": epoch, **full_schedule.state_dict()})
            emit_plan("checkpoint", kind="last", action="overwritten" if last_existed else "saved", epoch=epoch,
                      path=str(output_dir / "weights_last.pt"), scope="regular_patches",
                      message=f"Saved completed epoch {epoch} checkpoint: {output_dir / 'weights_last.pt'}")
            if best_written:
                emit_plan("checkpoint", kind="best", action="overwritten" if best_existed else "saved", epoch=epoch,
                          path=str(output_dir / "weights_best.pt"), improved=improved,
                          **epoch_record["validation_selection"],
                          message=f"{'New best' if improved else 'Tied best'} regular validation {model_config['validation_selection']['metric']}={score:.6g} at epoch {epoch}.")
        if not callbacks.emit(
            "progress",
            message=f"UNet {'training' if training_only else 'validation'} epoch {epoch}",
            current=global_step,
            maximum=total_steps,
            epoch=epoch,
            step=global_step,
            total_epochs=train_config.epochs,
            total_steps=total_steps,
            validation_reconstruction=patch_reconstruction,
            full_validation=epoch_record.get("full_validation"),
            learning_rate=lr_scheduler.current_lr,
            losses={f"val/{key}": value for key, value in epoch_record["val_losses"].items()},
            metrics={**{f"val/{key}": value for key, value in epoch_record["val_metrics"].items()},
                     **({"full_val/panoptic_quality": score} if run_full_validation and detected_task == "instance_friendly" else {})},
            last_checkpoint_path=str(output_dir / "weights_last.pt"),
            best_checkpoint_path=str(output_dir / "weights_best.pt")
            if (output_dir / "weights_best.pt").exists()
            else None,
        ):
            return _cancel_training(
                callbacks,
                output_dir,
                model,
                optimizer,
                lr_scheduler,
                epoch,
                global_step,
                detected_task,
                arch,
                model_config,
            )

        if validation_data is not None:
            check_cancel()
            try:
                preview_event = save_enlarged_previews(validation_data, anchors, model, device, output_dir, epoch,
                                                      PostprocessingConfig(**patch_reconstruction["postprocessing"])
                                                      if patch_reconstruction is not None else train_config.postprocessing,
                                                      emit=emit_plan, check_cancel=check_cancel,
                                                      dtype=training_dtype)
            except TrainingStopped:
                raise
            except Exception as exc:
                anchors.clear()
                logger.exception("Optional preview generation failed")
                emit_plan("warning", epoch=epoch, phase="preview", status="failed", error_class=type(exc).__name__,
                          message=f"Preview generation failed; regular checkpoints are saved: {exc}")
                preview_event = None
        else:
            preview_event = _save_previews(
                output_dir, epoch, detected_task, model, val_loader, device, train_config.preview_count,
                patch_reconstruction["postprocessing"] if patch_reconstruction is not None else None,
                scope="training" if training_only else "validation",
            )
        if preview_event is not None:
            latest_preview_path = preview_event["latest_preview_path"]
            callbacks.emit(
                "preview",
                message=f"UNet {'training' if training_only else 'validation'} preview epoch {epoch}",
                preview_scope="training" if training_only else "validation",
                current=global_step,
                maximum=total_steps,
                epoch=epoch,
                **preview_event,
            )
        if volumetric:
            check_cancel()
        if validation_data is not None and full_request is not None:
            check_cancel()
            assert full_schedule is not None
            full_schedule.started()
            write_json(output_dir / "validation_state.json", {"epoch": epoch, **full_schedule.state_dict()})
            try:
                full_metrics = full_validation(model, validation_data, device, epoch, train_config.postprocessing,
                                               emit=emit_full_progress, check_cancel=check_cancel, dtype=training_dtype,
                                               target_cache=instance_target_cache)
            except TrainingStopped:
                full_history.append({**full_request, "status": "cancelled"})
                write_json(output_dir / "full_validation_metrics.json", {"history": full_history})
                full_schedule.finish("cancelled", message="Full validation cancelled; regular checkpoints are saved.")
                raise
            except Exception as exc:
                logger.exception("Optional full validation failed")
                diagnostic = {**full_request, "status": "failed", "error": str(exc), "error_class": type(exc).__name__}
                completion: dict[str, Any] = {"message": f"Full validation failed; regular checkpoints are saved: {exc}",
                              "error": str(exc), "error_class": type(exc).__name__}
            else:
                diagnostic = {**full_request, "status": "completed", "metrics": full_metrics}
                completion = {"metrics": full_metrics, "message": f"Full validation completed after epoch {epoch}."}
            full_history.append(diagnostic)
            write_json(output_dir / "full_validation_metrics.json", {"history": full_history})
            full_schedule.finish(diagnostic["status"], **completion)
            check_cancel()
        if run_full_validation and train_config.validation.early_stopping_patience and full_validation_bad >= train_config.validation.early_stopping_patience:
            logger.info("Early stopping after %s full validations without improvement", full_validation_bad)
            break

    best_path = output_dir / "weights_best.pt"
    if not best_path.exists():
        best_path = output_dir / "weights_last.pt"
    _atomic_copy(best_path, output_dir / "model.pt")
    result = {
        "model_dir": str(output_dir),
        "model_path": str(output_dir / "model.pt"),
        "task": detected_task,
        "epochs": train_config.epochs,
        "best_score": best_score if math.isfinite(best_score) else None,
        "metrics": history[-1] if history else {},
        "loss_weights": effective_loss_weights,
        "target_sparsity": target_sparsity,
        "learning_rate": lr_scheduler.current_lr,
        "lr_scheduler": lr_scheduler.state_dict(),
        "metrics_path": str(output_dir / "metrics.json"),
        "config_path": str(output_dir / "config.json"),
        "dataset_statistics_path": str(output_dir / "dataset_statistics.json") if instance_scale_enabled else None,
        "dataset_fingerprint_path": str(output_dir / "dataset_fingerprint.json"),
        "model_metadata_path": str(output_dir / "model_metadata.json"),
        "dataset_plan_path": str(output_dir / "dataset_plan.json"),
        "latest_preview_path": latest_preview_path,
        "config": model_config,
        "full_validation_history_path": str(output_dir / "full_validation_metrics.json") if full_history else None,
        "full_validation_failures": sum(item["status"] == "failed" for item in full_history),
    }
    if full_history and history and full_history[-1]["epoch"] == history[-1]["epoch"] and full_history[-1]["status"] == "completed":
        result["metrics"] = {**result["metrics"], "full_validation": full_history[-1]["metrics"]}
    callbacks.emit(
        "complete",
        message="UNet training complete",
        current=total_steps,
        maximum=total_steps,
        model_dir=result["model_dir"],
        model_path=result["model_path"],
        task=detected_task,
        epochs=train_config.epochs,
        best_score=best_score if math.isfinite(best_score) else None,
        learning_rate=lr_scheduler.current_lr,
        metrics_path=result["metrics_path"],
        config_path=result["config_path"],
        latest_preview_path=latest_preview_path,
        full_validation_failures=result["full_validation_failures"],
    )
    logger.info("Training complete: %s", result)
    return result


def _cancel_training(
    callbacks: CallbackDispatcher,
    output_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LearningRateScheduler,
    epoch: int,
    step: int,
    task: str,
    arch: ArchitectureConfig,
    model_config: dict[str, Any],
) -> dict[str, Any]:
    cancelled_path = output_dir / "weights_cancelled.pt"
    _save_checkpoint(
        cancelled_path,
        model,
        optimizer,
        scheduler,
        epoch,
        task,
        arch,
        {"cancelled": True, "epoch": epoch, "step": step},
        model_config,
    )
    if not (output_dir / "weights_last.pt").exists():
        _atomic_copy(cancelled_path, output_dir / "weights_last.pt")
    payload = {
        "cancelled": True,
        "epoch": epoch,
        "step": step,
        "model_dir": str(output_dir),
        "last_checkpoint_path": str(output_dir / "weights_last.pt"),
        "cancelled_checkpoint_path": str(cancelled_path),
        "best_checkpoint_path": str(output_dir / "weights_best.pt")
        if (output_dir / "weights_best.pt").exists()
        else None,
    }
    callbacks.emit("cancelled", message="UNet training cancelled", current=step, maximum=step, **payload)
    return payload
