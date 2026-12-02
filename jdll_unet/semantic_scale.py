"""Informative semantic-region scale diagnostics for training and inference."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage as ndi


@dataclass
class IndexedRegions:
    analysis: Any
    classes: Any
    pixel_factor: float


def source_box_median(mask=None, index=None, bounds=(), dimensions="2d"):
    """Median XY bounding rectangle of individual foreground regions in one source."""
    interior, all_boxes = [], []

    def add(box, shape):
        area = np.prod([b - a for a, b in box[-2:]], dtype=np.int64)
        if area:
            all_boxes.append(int(area))
            if all(a > 0 and b < n for (a, b), n in zip(box, shape, strict=True)):
                interior.append(int(area))

    if index is not None:
        analysis = index.statistics(bounds)
        # A multi-plane ROI is one annotated region in the original volume.
        for region in analysis.objects.values():
            add(region.bounds, analysis.shape)
    else:
        planes = mask if dimensions != "3d" and mask.ndim == 3 else (mask,)
        for plane in planes:
            for label in np.unique(plane):
                if label <= 0:
                    continue
                components, _ = ndi.label(plane == label)
                for slices in ndi.find_objects(components):
                    add(tuple((s.start, s.stop) for s in slices), plane.shape)
    return float(np.median(interior or all_boxes)) if all_boxes else None


def box_distribution(areas):
    values = np.asarray(areas, dtype=np.float64)
    values = values[np.isfinite(values) & (values > 0)]
    if not values.size:
        return {"sources": 0, "unit": "xy_box_area_px2"}
    low, high = values.min(), values.max()
    if low == high:
        low, high = low / np.sqrt(2), high * np.sqrt(2)
    edges = np.geomspace(low, high, 33)
    edges[0], edges[-1] = low, high
    counts = np.histogram(values, bins=edges)[0]
    return {"sources": len(values), "unit": "xy_box_area_px2",
            **{f"p{q}": float(np.percentile(values, q)) for q in (10, 50, 90)},
            "edges": edges.tolist(), "counts": counts.tolist()}


def semantic_finetune_factor(parent, current):
    if min(parent.get("sources", 0), current.get("sources", 0)) < 3 or parent.get("unit") != current.get("unit"):
        return 1.0
    old, new = (np.array([d.get(f"p{q}", np.nan) for q in (10, 50, 90)], dtype=float)
                for d in (parent, current))
    if not (np.all(np.isfinite([old, new])) and np.all(old > 0) and np.all(new > 0)):
        return 1.0
    factors = np.sqrt(old / new)
    if factors.max() <= 1.25 * factors.min():
        scale = factors[1]
    elif old[0] <= new[0] and new[-1] <= old[-1]:
        scale = np.clip(factors[1], factors[0], factors[-1])
    else:
        return 1.0
    return 1.0 if 1 / 1.10 <= scale <= 1.10 else float(np.clip(scale, 0.25, 4))


def _region_measures(binary: npt.NDArray[np.bool_]) -> tuple[list[int], list[int]]:
    labels, count = ndi.label(binary, structure=ndi.generate_binary_structure(binary.ndim, 1))
    if count == 0:
        return [], []
    sizes = np.bincount(labels.ravel())[1:]
    border_ids: set[int] = set()
    for axis in range(binary.ndim):
        border_ids.update(int(value) for value in np.unique(np.take(labels, (0, -1), axis=axis)) if value)
    all_sizes = [int(value) for value in sizes]
    interior_sizes = [int(value) for index, value in enumerate(sizes, start=1) if index not in border_ids]
    return interior_sizes, all_sizes


def _summary(primary: list[float], fallback: list[float], border_count: int) -> dict[str, Any]:
    selected = primary or fallback
    values = np.asarray(selected, dtype=np.float64)
    result: dict[str, Any] = {
        "count": len(selected),
        "interior_count": len(primary),
        "all_count": len(fallback),
        "border_touching_count": border_count,
        "border_touching_fraction": border_count / len(fallback) if fallback else 0.0,
        "used_border_fallback": not primary and bool(fallback),
    }
    for name, percentile in (("p10", 10), ("p25", 25), ("median", 50), ("p75", 75), ("p90", 90)):
        result[name] = float(np.percentile(values, percentile)) if values.size else None
    return result


def semantic_scale_diagnostics(
    masks: Iterable[npt.NDArray[Any]],
    *,
    dimensions: str,
    patch_size: tuple[int, ...],
    label_values: Iterable[int],
) -> dict[str, Any]:
    """Summarize connected semantic-region occupancy relative to the model patch."""

    if dimensions not in {"2d", "2.5d", "3d"}:
        raise ValueError(f"Unsupported dimensions: {dimensions}")
    denominator = float(np.prod(patch_size[-2:] if dimensions == "2.5d" else patch_size))
    classes = sorted({int(value) for value in label_values if int(value) != 0})
    keys: list[int | str] = ["foreground", *classes]
    primary: dict[int | str, list[float]] = {key: [] for key in keys}
    fallback: dict[int | str, list[float]] = {key: [] for key in keys}
    border_counts: dict[int | str, int] = dict.fromkeys(keys, 0)
    cases = 0

    for source in masks:
        cases += 1
        if isinstance(source, IndexedRegions):
            analysis = source.analysis
            plane_mode = dimensions != "3d" and len(analysis.shape) == 3
            groups = analysis.planes if plane_mode else (analysis.objects,)
            shape = analysis.shape[-2:] if plane_mode else analysis.shape
            for group in groups:
                for obj, region in group.items():
                    cls = source.classes[obj] if source.classes is not None else obj
                    if cls <= 0:
                        continue
                    value = region.count * source.pixel_factor / denominator
                    for key in ("foreground", int(cls)):
                        if key not in primary:
                            continue
                        fallback[key].append(value)
                        if region.touches_border(shape):
                            border_counts[key] += 1
                        else:
                            primary[key].append(value)
            continue
        mask, pixel_factor = source if isinstance(source, tuple) else (source, 1.)
        planes = mask if dimensions in {"2d", "2.5d"} and mask.ndim == 3 else (mask,)
        for plane in planes:
            for key in keys:
                binary = plane > 0 if key == "foreground" else plane == key
                interior, all_regions = _region_measures(binary)
                primary[key].extend(value * pixel_factor / denominator for value in interior)
                fallback[key].extend(value * pixel_factor / denominator for value in all_regions)
                border_counts[key] += len(all_regions) - len(interior)

    return {
        "measure": "connected_region_fraction",
        "reference_domain": "resampled_model_space",
        "reference": {
            "2d": "patch_xy_area",
            "2.5d": "center_slice_patch_xy_area",
            "3d": "patch_volume",
        }[dimensions],
        "patch_size": list(patch_size),
        "cases_measured": cases,
        "pooled_foreground": _summary(primary["foreground"], fallback["foreground"], border_counts["foreground"]),
        "per_class": {str(key): _summary(primary[key], fallback[key], border_counts[key]) for key in classes},
    }


def compare_semantic_region_fraction(value: float, diagnostics: dict[str, Any]) -> dict[str, Any]:
    """Compare an inference estimate with the pooled training distribution."""

    if not np.isfinite(value) or value <= 0:
        raise ValueError("semantic region fraction must be a positive finite number")
    stats = diagnostics.get("pooled_foreground", {})
    median, p10, p90 = stats.get("median"), stats.get("p10"), stats.get("p90")
    if median is None:
        return {"provided_fraction": value, "status": "training_distribution_unavailable", "warning": False}
    status = "within_training_p10_p90"
    if p10 is not None and value < float(p10):
        status = "below_training_p10"
    elif p90 is not None and value > float(p90):
        status = "above_training_p90"
    return {
        "provided_fraction": value,
        "training_median": float(median),
        "training_p10": float(p10) if p10 is not None else None,
        "training_p90": float(p90) if p90 is not None else None,
        "ratio_to_training_median": value / float(median),
        "status": status,
        "warning": status != "within_training_p10_p90",
    }
