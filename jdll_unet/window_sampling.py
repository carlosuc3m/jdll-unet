"""Fit JDLL's automatic split at the geometry used by this run's crop reader."""

import os
import itertools
from dataclasses import replace

import numpy as np
from jdll_roi import indexed, open_index

from .crop_reading import CropArray
from .errors import DatasetError
from .geometry import padding_extents


class ModelGridArray:
    """Region-readable view on the planner's pixel-center grid, with virtual source edges."""

    def __init__(self, source, shape, *, mask):
        self.source, self.spatial, self.mask = source, tuple(shape), mask
        self.shape = self.spatial if mask else (source.shape[0], *self.spatial)
        self.ndim = len(self.shape)

    def __getitem__(self, selection):
        from scipy.ndimage import map_coordinates
        region = selection if self.mask else selection[1:]
        native = self.source.shape[-len(region):]
        if tuple(native) == self.spatial:
            return self.source[selection]
        axes = [(np.arange(*s.indices(n)) + .5) * (d/n) - .5 for s,n,d in zip(region,self.spatial,native)]
        if self.mask:
            indices = [np.clip(np.floor(a+.5).astype(int),0,d-1) for a,d in zip(axes,native)]
            slices = tuple(slice(a[0],a[-1]+1) for a in indices)
            return self.source[slices][np.ix_(*(a-a[0] for a in indices))]
        low = [max(0,int(np.floor(a[0]))) for a in axes]
        slices = tuple(slice(l,min(d,int(np.ceil(a[-1]))+1)) for a,l,d in zip(axes,low,native))
        image = self.source[(selection[0], *slices)]
        coords = np.meshgrid(*(a-l for a,l in zip(axes,low)), indexing="ij")
        return np.stack([map_coordinates(c,coords,order=1,mode="nearest") for c in image])


def resolve_windows(pairs, fit, planner, preparation, reader, dimensions, cfg, run, emit, check, small):
    sources = {os.path.relpath(p.image, run.source_root).replace(os.sep, "/"): p for p in pairs}
    by_stem = {p.stem: k for k, p in sources.items()}
    fits = {}
    source_stats = {}
    emit("message", message="Finding a suitable training and validation split…")

    def grids(keys):
        if keys in fits:
            return fits[keys][1]
        result = {k: ([], []) for k in sources}
        try:
            geometry = fit([sources[k] for k in keys], list(sources.values()), candidate=True)
        except DatasetError:
            if len(keys) == len(sources):
                raise
            fits[keys] = None, result
            return result
        semantic = geometry.task != "instance_friendly"
        for item in geometry.case_sampling:
            key = by_stem[item["source"]]
            pair = sources[key]
            role = int(item["split"] == "val")
            if key not in source_stats:
                index = open_index(pair.mask) if indexed(pair.mask) else None
                lookup = reader.session.roi_values.get(str(pair.mask))
                analysis = (index.statistics(lookup=np.arange(len(index.default))) if index is not None
                            else preparation.statistics(pair, dimensions, reader, original=semantic))
                source_stats[key] = index, lookup, analysis
            index, lookup, analysis = source_stats[key]
            patch = geometry.memory.resolved_patch
            shape = pair.domain_shape[-len(patch):]
            scale = (np.array(item["real_resampled_shape"]) / shape *
                     np.array(patch) / item["nominal_extraction_shape"])
            for z in item["eligible_centers"] if item["eligible_centers"] is not None else (None,):
                objects = analysis.objects if z is None else analysis.planes[z]
                array = CropArray(pair, reader, mask=True, original_mask=semantic, center_z=z)
                grid = planner.MaskGrid(key, shape, patch, scale, objects, array=array, index=index,
                                        plane=z, lookup=lookup, semantic=semantic)
                if geometry.task == "binary_semantic":
                    grid.binary = True
                if dimensions == "2.5d":
                    grid.context = int(cfg.context_slices) // 2 * item["context_stride"]
                result[key][role].append(grid)
        fits[keys] = geometry, result
        return result

    keys = tuple(sorted(sources))
    grids(keys)
    geometry = fits[keys][0]
    classes = ({1} if geometry.task == "binary_semantic" else
               set(geometry.info.label_values) - {0} if geometry.task == "multiclass_semantic" else set())
    route, train, val = planner.allocate(keys, grids, classes=classes, semantic=bool(classes),
                                         small=small, seed=cfg.seed, check=check)
    if not train:
        raise DatasetError("No foreground survives at the resolved training patch and scale.")
    windowed = route == "windows"
    train_keys = tuple(sorted({a.source for a in train})) if windowed else tuple(sorted(train))
    val_keys = tuple(sorted({a.source for a in val})) if windowed else tuple(sorted(val))
    fitted = fits[train_keys][0]
    result = replace(fitted, val=[p for p in fitted.val if by_stem[p.stem] in val_keys],
                     case_sampling=[r for r in fitted.case_sampling
                                    if r["split"] == "train" or by_stem[r["source"]] in val_keys],
                     windows=dict(route=route, train=train, val=val, by_stem=by_stem))
    if route == "whole_small":
        tiles = []
        for key in val_keys:
            for grid in fits[train_keys][1][key][1]:
                axes = [range(0, n, p) for n,p in zip(grid.shape,grid.patch)]
                for origin in itertools.product(*axes):
                    tiles.append(planner.Anchor(key, grid.plane, origin, grid.patch, grid.shape,
                                 grid.outline(origin), frozenset()))
        result.windows["tiles"] = tiles
    preparation.set_label_convention(result.train, dimensions)
    preparation.instance_mode = result.task == "instance_friendly"
    from collections import Counter
    reads = Counter(sources[a.source].image for a in train+val) if windowed else {
        sources[k].image: max(1,int(np.prod(np.ceil(np.array(g.shape)/g.patch))))
        for k in keys for g in fits[train_keys][1][k][int(k in val_keys)]}
    reader.plan_sources(reads,run.directory, cfg.num_workers)
    run.record_windows(route, sources, train, val, cfg.seed, fitted.memory.resolved_patch)
    return result


class WindowSampler:
    has_foreground = True

    def __init__(self, anchor, held, native_shape, working_shape, training):
        ratio = np.array(working_shape) / native_shape
        self.bounds = np.array(anchor.native_bounds) * ratio[:, None]
        self.held = [np.array(a.native_bounds) * ratio[:, None] for a in held
                     if a.source == anchor.source and (a.plane is None or
                         abs(a.plane - anchor.plane) <= a.context + anchor.context)]
        self.training = training

    def starts(self, mask, patch_size, rng, **kwargs):
        pads = padding_extents(tuple(mask.shape), patch_size, kwargs["max_padding_ratio"])
        center = self.bounds.mean(axis=1)
        if self.training:
            center += rng.uniform(-.2, .2, len(center)) * np.diff(self.bounds).ravel()
        start = np.rint(center - np.asarray(patch_size) / 2).astype(int)
        # A virtually padded edge crop must still intersect the real source.
        start = np.clip(start, 1 - np.asarray(patch_size), np.asarray(mask.shape) - 1)
        return start + np.array([a for a, _ in pads])

    def validity(self, selection):
        start = np.array([s.start for s in selection])
        shape = np.array([s.stop for s in selection]) - start
        result = np.ones(shape, bool)
        for region in self.held:
            lo = np.maximum(0, np.floor(region[:, 0]).astype(int) - start)
            hi = np.minimum(shape, np.ceil(region[:, 1]).astype(int) - start)
            if np.all(lo < hi):
                result[tuple(slice(a,b) for a,b in zip(lo,hi))] = False
        return result
