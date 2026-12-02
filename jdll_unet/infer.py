"""Model loading and tiled inference for JDLL UNet."""

from __future__ import annotations

import os
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from itertools import islice, product
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from .callbacks import CallbackDispatcher
from .config import ArchitectureConfig, read_json, resolve_device
from .device_ops import MPS_3D_NOTICE, interpolate, validate_device_dimensions
from .errors import InferenceCancelled, InferenceError, ModelLoadError
from .image_reading import image_reading_session
from .io import load_image, normalize_image
from .losses import primary_logits
from .model import build_unet
from .planning import read_spacing, resolve_context_stride, restore_continuous_maps
from .postprocess import postprocess_binary, postprocess_instance, postprocess_multiclass
from .scale import instance_scale_factor, resize_2d_channels, resolve_instance_scale_mode
from .semantic_scale import compare_semantic_region_fraction


def _model_cache_size() -> int:
    try:
        return max(1, int(os.environ.get("JDLL_UNET_MODEL_CACHE_SIZE", "2")))
    except ValueError:
        return 2


_MAX_MODEL_CACHE_SIZE = _model_cache_size()
_MODEL_CACHE: OrderedDict[tuple[str, str], tuple[torch.nn.Module, dict[str, Any]]] = OrderedDict()


@dataclass(frozen=True, slots=True)
class _TileLayout:
    padded_shape: tuple[int, ...]
    starts_by_axis: tuple[tuple[int, ...], ...]

    @property
    def count(self) -> int:
        return int(np.prod([len(starts) for starts in self.starts_by_axis]))


@dataclass(slots=True)
class _InferenceProgress:
    callbacks: CallbackDispatcher
    total_patches: int = 0
    completed_patches: int = 0
    stage: str = "input"

    def check(self, stage: str) -> None:
        self.stage = stage
        if self.callbacks.cancel_requested():
            raise InferenceCancelled("UNet inference cancelled")

    def patch_start(self, starts: tuple[int, ...]) -> None:
        self.check("prediction")
        patch_index = self.completed_patches + 1
        if not self.callbacks.emit(
            "inference_progress",
            message=f"UNet inference patch {patch_index}/{self.total_patches}",
            current=self.completed_patches,
            maximum=self.total_patches,
            phase="patch_start",
            patch_index=patch_index,
            total_patches=self.total_patches,
            spatial_starts=list(starts),
        ):
            raise InferenceCancelled("UNet inference cancelled")

    def patch_end(self) -> None:
        self.completed_patches += 1
        patch_index = self.completed_patches
        if not self.callbacks.emit(
            "inference_progress",
            message=f"Finished UNet inference patch {patch_index}/{self.total_patches}",
            current=patch_index,
            maximum=self.total_patches,
            phase="patch_end",
            patch_index=patch_index,
            total_patches=self.total_patches,
        ):
            raise InferenceCancelled("UNet inference cancelled")
        self.check("prediction")


def clear_model_cache() -> None:
    """Clear loaded inference models from the current Appose process."""

    _MODEL_CACHE.clear()


def _checkpoint_from_path(model_path: Path) -> Path:
    if model_path.is_dir():
        return model_path / "model.pt"
    return model_path


def _config_from_checkpoint(checkpoint: Path, state: dict[str, Any]) -> dict[str, Any]:
    folder_config = checkpoint.parent / "config.json"
    if folder_config.exists():
        config = read_json(folder_config)
        embedded = state.get("model_config", {})
        if embedded.get("validation_selection", {}).get("metric") == "panoptic_quality":
            config["postprocessing"] = embedded["postprocessing"]
        metadata_path = checkpoint.parent / "model_metadata.json"
        if metadata_path.exists():
            config["_model_metadata"] = read_json(metadata_path)
        return config
    if "model_config" in state:
        return state["model_config"]
    raise ModelLoadError(f"Cannot find config.json or embedded model_config for {checkpoint}")


def load_model(model_path: str | Path, device: str | torch.device = "cpu") -> tuple[torch.nn.Module, dict[str, Any]]:
    requested_device = resolve_device(str(device)) if not isinstance(device, torch.device) else device
    checkpoint = _checkpoint_from_path(Path(model_path))
    cache_key = (str(checkpoint.resolve()), str(requested_device))
    if cache_key in _MODEL_CACHE:
        _MODEL_CACHE.move_to_end(cache_key)
        return _MODEL_CACHE[cache_key]
    if not checkpoint.exists():
        raise ModelLoadError(f"Model checkpoint does not exist: {checkpoint}")
    state = torch.load(checkpoint, map_location=requested_device, weights_only=False)
    if not isinstance(state, dict):
        raise ModelLoadError(f"Checkpoint {checkpoint} does not contain a state dictionary")
    config = _config_from_checkpoint(checkpoint, state)
    arch_payload = config.get("architecture_config") or state.get("architecture_config")
    if not arch_payload:
        raise ModelLoadError(f"Missing architecture_config for {checkpoint}")
    arch = ArchitectureConfig.from_dict(arch_payload)
    validate_device_dimensions(requested_device, arch.dimensions)
    model = build_unet(arch).to(requested_device)
    model.load_state_dict(state.get("state_dict", state))
    model.eval()
    _MODEL_CACHE[cache_key] = (model, config)
    while len(_MODEL_CACHE) > _MAX_MODEL_CACHE_SIZE:
        _MODEL_CACHE.popitem(last=False)
    return model, config


def _parse_tile_size(value: Any, dimensions: str) -> tuple[int, ...]:
    expected = 3 if dimensions == "3d" else 2
    if isinstance(value, int):
        tile_size = tuple([value] * expected)
    elif isinstance(value, (list, tuple)) and len(value) == expected:
        tile_size = tuple(int(item) for item in value)
    else:
        raise InferenceError(f"tile_size must be an int or a length-{expected} sequence")
    if any(item <= 0 for item in tile_size):
        raise InferenceError("tile_size values must be positive")
    return tile_size


def _parse_overlap(value: Any) -> float:
    overlap = float(value)
    if not 0 <= overlap < 1:
        raise InferenceError("tile_overlap must be in [0, 1)")
    return overlap


def _pad_image(image: np.ndarray, patch_size: tuple[int, ...]) -> tuple[np.ndarray, tuple[int, ...]]:
    spatial_shape = tuple(int(item) for item in image.shape[1:])
    pads = [max(0, patch - size) for patch, size in zip(patch_size, spatial_shape, strict=True)]
    if all(pad == 0 for pad in pads):
        return image, spatial_shape
    padded = np.pad(image, ((0, 0), *((0, pad) for pad in pads)), mode="constant")
    return padded, spatial_shape


def _starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, max(1, length - tile + 1), stride))
    last = length - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


def _tile_layout(spatial_shape: tuple[int, ...], tile_size: tuple[int, ...], overlap: float) -> _TileLayout:
    padded_shape = tuple(max(length, tile) for length, tile in zip(spatial_shape, tile_size, strict=True))
    strides = tuple(max(1, int(tile * (1.0 - overlap))) for tile in tile_size)
    starts_by_axis = tuple(
        tuple(_starts(length, tile, stride))
        for length, tile, stride in zip(padded_shape, tile_size, strides, strict=True)
    )
    return _TileLayout(padded_shape, starts_by_axis)


def tiled_predict(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
    tile_size: tuple[int, ...],
    overlap: float = 0.25,
    *,
    layout: _TileLayout | None = None,
    progress: _InferenceProgress | None = None,
    blend_mode: str = "constant",
    batch_size: int = 1,
) -> np.ndarray:
    if blend_mode not in {"constant", "gaussian"}:
        raise InferenceError("tile_blending must be constant or gaussian")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise InferenceError("Tile batch_size must be a positive integer")
    # Preserve per-patch callbacks and their cancellation boundaries.
    if progress is not None:
        batch_size = 1
    image, original_shape = _pad_image(image, tile_size)
    spatial_shape = tuple(int(item) for item in image.shape[1:])
    layout = layout or _tile_layout(original_shape, tile_size, overlap)
    if layout.padded_shape != spatial_shape:
        raise InferenceError("Tile layout does not match the prepared image shape")
    output_channels = int(cast(ArchitectureConfig, model.config).output_channels)
    accum = torch.zeros((output_channels, *spatial_shape), dtype=torch.float32, device=device)
    counts = torch.zeros((1, *spatial_shape), dtype=torch.float32, device=device)
    importance = torch.ones(tile_size, dtype=torch.float32, device=device)
    if blend_mode == "gaussian":
        for axis, length in enumerate(tile_size):
            coordinate = (torch.arange(length, device=device) - (length - 1) / 2) / (length / 8)
            axis_shape = [1] * len(tile_size)
            axis_shape[axis] = length
            importance *= torch.exp(-0.5 * coordinate.square()).reshape(axis_shape)
        importance = (importance / importance.max()).clamp_min(1e-6)
    def predict_batch(slices: list[tuple[slice, ...]]) -> torch.Tensor:
        patches = (image[(slice(None), *slices[0])][None] if len(slices) == 1
                   else np.stack([image[(slice(None), *region)] for region in slices]))
        patches = patches.astype(np.float32, copy=False)
        patch_t = torch.from_numpy(patches).to(device)
        logits = primary_logits(model(patch_t))
        if logits.shape[2:] != tuple(tile_size):
            mode = "trilinear" if len(tile_size) == 3 else "bilinear"
            logits = interpolate(logits, size=tile_size, mode=mode, align_corners=False)
        return logits

    starts_iterator = iter(product(*layout.starts_by_axis))
    with torch.inference_mode():
        while starts_batch := list(islice(starts_iterator, batch_size)):
            regions = [tuple(slice(start, start + tile) for start, tile in zip(starts, tile_size, strict=True))
                       for starts in starts_batch]
            offset = 0
            while offset < len(regions):
                current = regions[offset:offset + batch_size]
                if progress is not None:
                    progress.patch_start(tuple(int(value) for value in starts_batch[offset]))
                try:
                    batch_logits = predict_batch(current)
                except torch.cuda.OutOfMemoryError:
                    if device.type != "cuda" or len(current) == 1:
                        raise
                    batch_size = max(1, len(current) // 2)
                else:
                    for region, patch_logits in zip(current, batch_logits, strict=True):
                        accum[(slice(None), *region)] += patch_logits * importance
                        counts[(slice(None), *region)] += importance
                    del batch_logits, patch_logits
                    offset += len(current)
                    if progress is not None:
                        progress.patch_end()
                    continue
                # The failed call's traceback and tensors are released here.
                torch.cuda.empty_cache()
    logits_array = (accum / counts.clamp_min(torch.finfo(counts.dtype).tiny)).detach().cpu().numpy()
    crop = tuple(slice(0, size) for size in original_shape)
    return logits_array[(slice(None), *crop)]


def _load_input(inputs: dict[str, Any] | np.ndarray, dimensions: str) -> np.ndarray:
    if isinstance(inputs, np.ndarray):
        image = inputs
        if dimensions in {"3d", "2.5d"}:
            if image.ndim == 3:
                if image.shape[-1] in {1, 3, 4} and image.shape[0] not in {1, 3, 4}:
                    raise InferenceError(f"3D model input looks like a 2D RGB image, got shape {image.shape}")
                out = image[None].astype(np.float32, copy=False)
            elif image.ndim == 4:
                out = image.astype(np.float32, copy=False)
            else:
                raise InferenceError(f"Unsupported 3D input image shape: {image.shape}")
        elif image.ndim == 2:
            out = image[None].astype(np.float32, copy=False)
        elif image.ndim == 3 and image.shape[-1] in {1, 3, 4}:
            out = np.moveaxis(image[..., :3], -1, 0).astype(np.float32, copy=False)
        elif image.ndim == 3:
            out = image.astype(np.float32, copy=False)
        else:
            raise InferenceError(f"Unsupported input image shape: {image.shape}")
        if not np.all(np.isfinite(out)):
            raise InferenceError("Inference input contains non-finite values")
        return np.ascontiguousarray(out)
    if "image" in inputs:
        return _load_input(np.asarray(inputs["image"]), dimensions)
    if "image_path" in inputs:
        return load_image(inputs["image_path"], dimensions=dimensions)
    raise InferenceError("Inference inputs must contain 'image' or 'image_path'")


def _validate_input_channels(image: np.ndarray, model_config: dict[str, Any]) -> None:
    expected = int(model_config.get("input_channels", image.shape[0]))
    dimensions = (model_config.get("architecture_config") or {}).get("dimensions", "2d")
    context_slices = int((model_config.get("architecture_config") or {}).get("context_slices", 3))
    expected_source = expected // context_slices if dimensions == "2.5d" else expected
    if image.shape[0] != expected_source:
        raise InferenceError(f"Model expects {expected} input channel(s), got {image.shape[0]}")
    expected_rank = 4 if dimensions in {"3d", "2.5d"} else 3
    if image.ndim != expected_rank:
        raise InferenceError(f"Model expects {dimensions} input rank {expected_rank}, got shape {image.shape}")


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))


def _context_stack(volume: np.ndarray, center_z: int, context_slices: int, stride: int = 1) -> np.ndarray:
    radius = context_slices // 2
    channels: list[np.ndarray] = []
    for modality in range(volume.shape[0]):
        for z in range(center_z - radius * stride, center_z + radius * stride + 1, stride):
            channels.append(
                volume[modality, z] if 0 <= z < volume.shape[1] else np.zeros(volume.shape[2:], dtype=volume.dtype)
            )
    return np.ascontiguousarray(np.stack(channels))


def _predict_25d(
    model: torch.nn.Module,
    volume: np.ndarray,
    device: torch.device,
    tile_size: tuple[int, int],
    overlap: float,
    context_slices: int,
    context_stride: int = 1,
    *,
    layout: _TileLayout | None = None,
    progress: _InferenceProgress | None = None,
    blend_mode: str = "constant",
) -> np.ndarray:
    predictions = [
        tiled_predict(
            model,
            _context_stack(volume, z, context_slices, context_stride),
            device,
            tile_size,
            overlap,
            layout=layout,
            progress=progress,
            blend_mode=blend_mode,
        )
        for z in range(volume.shape[1])
    ]
    return np.ascontiguousarray(np.stack(predictions, axis=1))


def _infer_impl(
    config: dict[str, Any],
    inputs: dict[str, Any] | np.ndarray,
    callbacks: CallbackDispatcher,
    progress: _InferenceProgress,
) -> dict[str, Any]:
    progress.check("input")
    model_path = config.get("model_path") or config.get("model_folder") or config.get("checkpoint")
    if model_path is None:
        raise InferenceError("Inference config requires model_path, model_folder, or checkpoint")
    device = resolve_device(str(config.get("device", "cpu")))
    model, model_config = load_model(model_path, device)
    dimensions = str((model_config.get("architecture_config") or {}).get("dimensions", "2d"))
    if device.type == "mps" and dimensions == "3d":
        callbacks.emit("warning", phase="device_compatibility", device="mps", execution="hybrid_3d", message=MPS_3D_NOTICE)
        progress.check("device_compatibility")
    progress.stage = "preprocessing"
    image = normalize_image(_load_input(inputs, dimensions), model_config.get("normalization"))
    _validate_input_channels(image, model_config)
    progress.check("preprocessing")
    original_spatial_shape = tuple(int(item) for item in image.shape[1:])
    task_name = str(model_config["task"])
    train_cfg = model_config.get("training", {})
    metadata = model_config.get("_model_metadata", {})
    dataset_plan = metadata.get("dataset_plan", {})
    spacing_cfg = train_cfg.get("spacing", {})
    input_spacing = None
    if isinstance(inputs, dict):
        supplied_spacing = inputs.get("spacing", config.get("spacing"))
        if supplied_spacing is not None:
            input_spacing = cast(tuple[float, float, float], tuple(float(value) for value in supplied_spacing))
        elif inputs.get("image_path") is not None and dimensions in {"2.5d", "3d"}:
            input_spacing, _spacing_source = read_spacing(Path(inputs["image_path"]))
    if input_spacing is None and dimensions in {"2.5d", "3d"}:
        input_spacing = cast(
            tuple[float, float, float], tuple(float(value) for value in spacing_cfg.get("default_spacing", (1, 1, 1)))
        )
    target_spacing = (
        cast(tuple[float, float, float], tuple(dataset_plan["target_spacing"]))
        if dataset_plan.get("target_spacing")
        else None
    )
    from .calibration import measured_spacing
    spatial_axes = "zyx" if dimensions == "3d" else "yx"
    source_spacing = (None,) * 3
    if isinstance(inputs, dict):
        if inputs.get("spacing_um") is not None:
            supplied = tuple(inputs["spacing_um"])
            if len(supplied) not in (2, 3) or any(v is not None and (not np.isfinite(v) or v <= 0) for v in supplied):
                raise InferenceError("spacing_um requires positive measured YX or ZYX spacings")
            source_spacing = (None,) * (3 - len(supplied)) + supplied
        elif inputs.get("spacing_path") or inputs.get("image_path"):
            source_spacing = measured_spacing(Path(inputs.get("spacing_path") or inputs["image_path"]))
        if all(v is not None for v in source_spacing):
            input_spacing = tuple(source_spacing)
    effective = (model_config.get("calibration") or {}).get("effective", {})
    native_to_base = np.ones(len(spatial_axes))
    if dimensions == "3d" and input_spacing is not None and target_spacing is not None:
        native_to_base = np.array(input_spacing) / target_spacing
    calibrated = bool(all(source_spacing[i] and a in effective for i, a in ((-2, "y"), (-1, "x"))))
    if calibrated:
        native_to_base[-2:] = [source_spacing[-2] / effective["y"], source_spacing[-1] / effective["x"]]
        if dimensions == "3d":
            native_to_base[0] = (source_spacing[0] / effective["z"] if source_spacing[0] and "z" in effective
                                 else np.sqrt(np.prod(native_to_base[-2:])))
    progress.stage = "planning"
    tile_size = (
        config.get("tile_size") or train_cfg.get("patch_size") or ([16, 96, 96] if dimensions == "3d" else [128, 128])
    )
    tile_size = _parse_tile_size(tile_size, dimensions)
    progress.stage = "preprocessing"
    semantic_scale_comparison = None
    semantic_scale_factor = 1.0
    if task_name in {"binary_semantic", "multiclass_semantic"}:
        supplied_fraction = config.get("semantic_region_fraction")
        semantic_values = {
            "semantic_box_area": config.get("semantic_box_area"),
            "semantic_region_area": config.get("semantic_region_area"),
            "semantic_region_volume": config.get("semantic_region_volume"),
            "semantic_region_size": config.get("semantic_region_size"),
            "object_size": config.get("object_size"),
        }
        if isinstance(inputs, dict):
            supplied_fraction = inputs.get("semantic_region_fraction", supplied_fraction)
            semantic_values = {
                key: inputs.get(key, value) for key, value in semantic_values.items()
            }
        provided_measures = {key: value for key, value in semantic_values.items() if value is not None}
        if len(provided_measures) > 1 or (supplied_fraction is not None and provided_measures):
            raise InferenceError("Provide exactly one semantic region fraction, area, volume, size, or object_size")
        if dimensions == "3d" and semantic_values["semantic_region_area"] is not None:
            raise InferenceError("Use semantic_region_volume rather than semantic_region_area for 3D inference")
        if dimensions != "3d" and semantic_values["semantic_region_volume"] is not None:
            raise InferenceError("Use semantic_region_area rather than semantic_region_volume for 2D/2.5D inference")
        supplied_measure = next(iter(provided_measures.values()), None)
        if supplied_measure is not None:
            try:
                diagnostic_patch = (metadata.get("semantic_scale_diagnostics") or {}).get("patch_size", tile_size)
                if semantic_values["semantic_box_area"] is not None:
                    supplied_fraction = float(supplied_measure) * np.prod(native_to_base[-2:])
                else:
                    supplied_fraction = float(supplied_measure) / float(np.prod(diagnostic_patch))
            except (TypeError, ValueError) as exc:
                raise InferenceError("semantic region size must be a positive number") from exc
        if supplied_fraction is not None:
            try:
                diagnostics = metadata.get("semantic_scale_diagnostics") or {}
                if semantic_values["semantic_box_area"] is not None:
                    boxes = model_config.get("semantic_boxes") or {}
                    diagnostics = {"pooled_foreground": {"p10": boxes.get("p10"), "median": boxes.get("p50"),
                                                         "p90": boxes.get("p90")}}
                semantic_scale_comparison = compare_semantic_region_fraction(float(supplied_fraction), diagnostics)
            except (TypeError, ValueError) as exc:
                raise InferenceError(str(exc)) from exc
            if semantic_scale_comparison["status"] == "training_distribution_unavailable":
                raise InferenceError(
                    "This model does not contain semantic scale diagnostics; retrain it before using semantic size normalization"
                )
            scale_power = 1 / (3 if dimensions == "3d" and semantic_values["semantic_box_area"] is None else 2)
            requested_scale = (1 / float(semantic_scale_comparison["ratio_to_training_median"])) ** scale_power
            try:
                minimum_scale = float(config.get("semantic_scale_min_factor", 0.25))
                maximum_scale = float(config.get("semantic_scale_max_factor", 4.0))
            except (TypeError, ValueError) as exc:
                raise InferenceError("semantic scale factor limits must be positive numbers") from exc
            if minimum_scale <= 0 or maximum_scale < minimum_scale:
                raise InferenceError("semantic scale factor limits must be positive and ordered")
            semantic_scale_factor = float(np.clip(requested_scale, minimum_scale, maximum_scale))
            semantic_scale_comparison["requested_scale_factor"] = requested_scale
            semantic_scale_comparison["applied_scale_factor"] = semantic_scale_factor
            semantic_scale_comparison["scale_was_clamped"] = not np.isclose(requested_scale, semantic_scale_factor)
            if semantic_scale_comparison.get("warning"):
                message = (
                    "Approximate semantic region fraction is "
                    f"{semantic_scale_comparison['status'].replace('_', ' ')} "
                    f"(ratio to training median: {semantic_scale_comparison['ratio_to_training_median']:.3g}). "
                    f"Applied semantic scale factor {semantic_scale_factor:.3g}."
                )
                warnings.warn(message, RuntimeWarning, stacklevel=2)
                callbacks.emit("warning", message=message, **semantic_scale_comparison)
    progress.stage = "planning"
    overlap = _parse_overlap(config.get("tile_overlap", 0.25))
    blend_mode = str(config.get("tile_blending", "constant")).lower()
    if blend_mode not in {"constant", "gaussian"}:
        raise InferenceError("tile_blending must be constant or gaussian")
    progress.stage = "preprocessing"
    inference_scale = 1.0
    scale_cfg = train_cfg.get("instance_scale_normalization", {})
    instance_scale_enabled = task_name == "instance_friendly" and bool(scale_cfg.get("enabled", False))
    object_size = config.get("object_size", config.get("object_diameter"))
    if object_size is None and isinstance(inputs, dict):
        object_size = inputs.get("object_size", inputs.get("object_diameter"))
    xy_hint = config.get("object_diameter_xy")
    if isinstance(inputs, dict):
        xy_hint = inputs.get("object_diameter_xy", xy_hint)
    if xy_hint is not None:
        if object_size is not None:
            raise InferenceError("Supply one object diameter hint")
        object_size = xy_hint
    if instance_scale_enabled and object_size is not None:
        size_unit = "physical units matching spacing" if dimensions == "3d" else "input pixels"
        try:
            object_size = float(object_size)
        except (TypeError, ValueError) as exc:
            raise InferenceError(f"object_size must be a positive number in {size_unit}") from exc
        if object_size <= 0 or not np.isfinite(object_size):
            raise InferenceError(f"object_size must be a positive finite number in {size_unit}")
        training_patch = _parse_tile_size(train_cfg.get("patch_size", tile_size), dimensions)
        scale_metadata = model_config.get("instance_scale") or metadata.get("instance_scale") or {}
        target_diameter = float(
            scale_metadata.get("model_space_p50") or scale_metadata.get(
                "target_object_size", train_cfg.get("target_object_size") or
                float(scale_cfg.get("target_object_fraction", 0.25)) * min(training_patch)
            )
        )
        if dimensions == "3d" and xy_hint is not None:
            if not scale_metadata.get("model_space_xy_p50"):
                raise InferenceError("This volumetric model lacks a model-space XY diameter reference")
            target_diameter = float(scale_metadata["model_space_xy_p50"])
        # Checkpoints predating the policy field used canonical normalization.
        scale_mode = resolve_instance_scale_mode(
            str(scale_metadata.get("mode", scale_cfg.get("mode", "canonical"))), dimensions
        )
        inference_scale = instance_scale_factor(
            target_diameter, object_size * (np.sqrt(np.prod(native_to_base[-2:])) if dimensions != "3d" or xy_hint is not None else 1),
            mode=scale_mode,
            min_scale=float(scale_cfg.get("min_effective_scale", 0.25)),
            max_scale=float(scale_cfg.get("max_effective_scale", 4.0)),
        )
    applied_factors = native_to_base * inference_scale * semantic_scale_factor
    shape = tuple(image.shape[-len(spatial_axes):])
    scaled_shape = tuple(max(1, round(n * f)) for n, f in zip(shape, applied_factors, strict=True))
    if scaled_shape != shape:
        if dimensions == "3d":
            image_t = torch.from_numpy(np.ascontiguousarray(image[None]))
            image = F.interpolate(image_t, size=scaled_shape, mode="trilinear", align_corners=False)[0].numpy()
        else:
            flat = image.reshape(-1, *shape)
            resized = resize_2d_channels(flat, cast(tuple[int, int], scaled_shape))
            image = np.ascontiguousarray(resized.reshape(*image.shape[:-2], *scaled_shape))
    progress.stage = "planning"
    context_slices = int((model_config.get("architecture_config") or {}).get("context_slices", 3))
    context_cfg = train_cfg.get("context", {})
    resolved_context = metadata.get("resolved_context", {})
    context_policy = str(resolved_context.get("stride_policy", context_cfg.get("stride_policy", "adjacent")))
    target_context_spacing = resolved_context.get("target_spacing")
    context_stride = resolve_context_stride(
        context_policy,
        fixed_stride=int(context_cfg.get("stride", 1)),
        target_spacing=float(target_context_spacing) if target_context_spacing is not None else None,
        z_spacing=float(input_spacing[0]) if input_spacing is not None else 1.0,
    )
    progress.check("planning")
    prepared_spatial_shape = tuple(int(value) for value in image.shape[1:])
    layout_shape = prepared_spatial_shape[-2:] if dimensions == "2.5d" else prepared_spatial_shape
    layout = _tile_layout(layout_shape, tile_size, overlap)
    total_patches = layout.count * (prepared_spatial_shape[0] if dimensions == "2.5d" else 1)
    progress.total_patches = total_patches
    if not callbacks.emit(
        "inference_progress",
        message=f"Starting UNet inference on {total_patches} patch(es)",
        current=0,
        maximum=total_patches,
        phase="inference_start",
        patch_index=0,
        total_patches=total_patches,
        dimensions=dimensions,
        original_shape=list(original_spatial_shape),
        prepared_shape=list(prepared_spatial_shape),
        tile_size=list(tile_size),
        tile_overlap=overlap,
    ):
        raise InferenceCancelled("UNet inference cancelled")
    progress.check("prediction")
    logits = (
        _predict_25d(
            model,
            image,
            device,
            cast(tuple[int, int], tile_size),
            overlap,
            context_slices,
            context_stride,
            layout=layout,
            progress=progress,
            blend_mode=blend_mode,
        )
        if dimensions == "2.5d"
        else tiled_predict(
            model,
            image,
            device,
            tile_size=tile_size,
            overlap=overlap,
            layout=layout,
            progress=progress,
            blend_mode=blend_mode,
        )
    )
    progress.check("reconstruction")
    if not callbacks.emit(
        "inference_progress",
        message="Reconstructing and postprocessing UNet prediction",
        current=total_patches,
        maximum=total_patches,
        phase="merge_start",
        patch_index=total_patches,
        total_patches=total_patches,
    ):
        raise InferenceCancelled("UNet inference cancelled")
    progress.check("reconstruction")
    if dimensions == "3d" and logits.shape[1:] != original_spatial_shape:
        logits = restore_continuous_maps(logits, original_spatial_shape)
    elif task_name != "instance_friendly" and logits.shape[1:] != original_spatial_shape:
        if dimensions == "2.5d":
            channels, depth = logits.shape[:2]
            restored = resize_2d_channels(
                logits.reshape(channels * depth, *logits.shape[2:]),
                cast(tuple[int, int], original_spatial_shape[-2:]),
            )
            logits = restored.reshape(channels, depth, *original_spatial_shape[-2:])
        else:
            logits = resize_2d_channels(logits, cast(tuple[int, int], original_spatial_shape))

    progress.check("postprocessing")
    post_cfg = dict(model_config.get("postprocessing", {}))
    post_overrides = config.get("postprocessing", {})
    if not isinstance(post_overrides, dict):
        raise InferenceError("postprocessing overrides must be a mapping")
    post_cfg.update(post_overrides)
    if task_name == "binary_semantic":
        probability = _sigmoid(logits[0])
        outputs = {"foreground_probability": probability}
        outputs.update(
            postprocess_binary(
                probability,
                threshold=float(post_cfg.get("threshold", 0.5)),
                min_object_size=int(post_cfg.get("min_object_size", 0)),
                fill_holes=bool(post_cfg.get("fill_holes", False)),
            )
        )
    elif task_name == "multiclass_semantic":
        exp = np.exp(logits - logits.max(axis=0, keepdims=True))
        probabilities = exp / exp.sum(axis=0, keepdims=True)
        outputs = {"probabilities": probabilities}
        outputs.update(postprocess_multiclass(probabilities, min_object_size=int(post_cfg.get("min_object_size", 0))))
    elif task_name == "instance_friendly":
        probabilities = _sigmoid(logits)
        if instance_scale_enabled and probabilities.shape[1:] != original_spatial_shape:
            if dimensions == "2.5d":
                channels, depth = probabilities.shape[:2]
                restored = resize_2d_channels(
                    probabilities.reshape(channels * depth, *probabilities.shape[2:]),
                    cast(tuple[int, int], original_spatial_shape[1:]),
                )
                probabilities = restored.reshape(channels, depth, *original_spatial_shape[1:])
            else:
                probabilities = resize_2d_channels(probabilities, cast(tuple[int, int], original_spatial_shape))
        outputs = {
            "foreground_probability": probabilities[0],
            "boundary_probability": probabilities[1],
            "distance_probability": probabilities[2],
        }
        outputs.update(
            postprocess_instance(
                probabilities[0],
                probabilities[1],
                probabilities[2],
                threshold=float(post_cfg.get("threshold", 0.5)),
                min_object_size=int(post_cfg.get("min_object_size", 0)),
                method=str(post_cfg.get("method", "distance_boundary_watershed")),
                seed_distance_threshold=float(post_cfg.get("seed_distance_threshold", 0.35)),
                seed_boundary_threshold=float(post_cfg.get("seed_boundary_threshold", 0.5)),
                seed_h=float(post_cfg.get("seed_h", 0.1)),
                min_seed_size=int(post_cfg.get("min_seed_size", 3)),
                boundary_weight=float(post_cfg.get("boundary_weight", 1.0)),
                connectivity=str(post_cfg.get("connectivity", "face")),
                spacing=tuple(input_spacing) if input_spacing is not None else None,
                min_object_size_physical=post_cfg.get("min_object_size_physical"),
                min_seed_size_physical=post_cfg.get("min_seed_size_physical"),
            )
        )
    else:
        raise ModelLoadError(f"Unsupported model task: {task_name}")

    metadata = {
        "task": task_name,
        "model_path": str(model_path),
        "input_shape": list(image.shape),
        "prepared_input_shape": [int(image.shape[0]), *prepared_spatial_shape],
        "original_input_shape": [int(image.shape[0]), *original_spatial_shape],
        "instance_scale_factor": inference_scale,
        "model_pixels_per_source_pixel": applied_factors.tolist(),
        "physical_calibration_applied": calibrated,
        "input_spacing": list(input_spacing) if input_spacing is not None else None,
        "target_spacing": list(target_spacing) if target_spacing is not None else None,
        "context_stride": context_stride if dimensions == "2.5d" else None,
        "semantic_scale_comparison": semantic_scale_comparison,
        "semantic_scale_factor": semantic_scale_factor,
        "total_patches": total_patches,
        "tile_size": list(tile_size),
        "tile_overlap": overlap,
        "tile_blending": blend_mode,
        "output_keys": sorted(outputs),
    }
    progress.check("postprocessing")
    if not callbacks.emit(
        "inference_progress",
        message="UNet inference finished",
        current=total_patches,
        maximum=total_patches,
        phase="inference_end",
        patch_index=total_patches,
        total_patches=total_patches,
    ):
        raise InferenceCancelled("UNet inference cancelled")
    progress.check("postprocessing")
    callbacks.emit("complete", message="UNet inference complete", **metadata)
    return {"metadata": metadata, "outputs": outputs}


def _cleanup_inference(device: torch.device) -> None:
    import gc

    gc.collect()
    try:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            ipc_collect = getattr(torch.cuda, "ipc_collect", None)
            if callable(ipc_collect):
                ipc_collect()
        elif device.type == "mps" and getattr(torch.backends, "mps", None) is not None:
            empty_cache = getattr(torch.mps, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
    except Exception:
        pass


def infer(
    config: dict[str, Any],
    inputs: dict[str, Any] | np.ndarray,
    task: Any = None,
    *,
    callback: Any = None,
) -> dict[str, Any]:
    """Run whole-image inference with optional generic progress callbacks."""

    callback_targets = [target for target in (task, callback) if target is not None]
    callbacks = CallbackDispatcher(callback_targets)
    progress = _InferenceProgress(callbacks)
    device = resolve_device(str(config.get("device", "cpu")))
    try:
        with image_reading_session(callbacks.emit):
            return _infer_impl(config, inputs, callbacks, progress)
    except InferenceCancelled:
        callbacks.emit(
            "cancelled",
            message="UNet inference cancelled",
            current=progress.completed_patches,
            maximum=progress.total_patches,
            stage=progress.stage,
            completed_patches=progress.completed_patches,
            total_patches=progress.total_patches,
        )
        raise
    except Exception as exc:
        callbacks.emit(
            "error",
            message=str(exc),
            error_class=exc.__class__.__name__,
            stage=progress.stage,
        )
        raise
    finally:
        _cleanup_inference(device)
