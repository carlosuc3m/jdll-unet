"""Fit JDLL's automatic split at the geometry used by this run's crop reader."""

import os
import itertools
from dataclasses import replace

import numpy as np
from jdll_roi import indexed, open_index

from .crop_reading import CropArray
from .errors import DatasetError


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
               set().union(*(set(p.label_values) for p in geometry.train)) - {0} if geometry.task == "multiclass_semantic" else set())
    route, train, val = planner.allocate(keys, grids, classes=classes, semantic=bool(classes),
                                         small=small, seed=cfg.seed, check=check, run=run,
                                         source_paths={k:(p.image,p.mask) for k,p in sources.items()})
    if not train:
        raise DatasetError("No foreground survives at the resolved training patch and scale.")
    windowed = route == "windows"
    train_keys = tuple(sorted({a.source for a in train})) if windowed else tuple(sorted(train))
    val_keys = tuple(sorted({a.source for a in val})) if windowed else tuple(sorted(val))
    fitted = fits[train_keys][0]
    if geometry.task == "multiclass_semantic" and val:
        import json
        from pathlib import Path
        covered = (set().union(*(a.classes for a in val)) if windowed else
                   set().union(*(set(sources[k].label_values) for k in val_keys))) - {0}
        name_file = Path(cfg.dataset_path) / "classes.json"
        names = json.loads(name_file.read_text(encoding="utf-8")) if name_file.is_file() else {}
        names = names.get("classes",names) if isinstance(names,dict) else {}
        def display(ids):
            return ", ".join(str(names.get(str(i),i) if isinstance(names,dict) else i) for i in sorted(ids)) or "none"
        emit("message", message=f"Validation covers {len(covered & classes)} of {len(classes)} foreground classes. "
             f"Scored: {display(covered & classes)}. Missing: {display(classes-covered)}.")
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
        self.native_bounds = np.array(anchor.native_bounds)
        self.held = [np.array(a.native_bounds) for a in held
                     if a.source == anchor.source and (a.plane is None or
                         abs(a.plane - anchor.plane) <= a.context + anchor.context)]
        self.training = training

    def read(self,image,mask,cfg,rng,spacing,object_diameter,metadata):
        """Invert the complete transform before reading either native source."""
        from scipy.ndimage import gaussian_filter,map_coordinates
        from .augment import EmptyPatchError, sample_scale_jitter
        shape = np.asarray(cfg.patch_size)
        native = np.asarray(mask.source.shape)
        axes = np.indices(shape,dtype=np.float32)
        centered = [a+.5-n/2 for a,n in zip(axes,shape)]
        physical = np.asarray(spacing if spacing is not None else np.ones(len(shape)))[-len(shape):]
        extent = self.native_bounds[:,1]-self.native_bounds[:,0]
        scale = np.ones(len(shape))
        if self.training:
            if cfg.instance_scale_enabled or len(shape)==3 and cfg.jitter_distribution=="log_uniform_mixture":
                jitter = sample_scale_jitter(cfg,rng)
                # The nominal source-to-model resize is already in extent.
                base = np.asarray(mask.spatial) / native
                scale = np.clip(jitter, cfg.min_effective_scale / base, cfg.max_effective_scale / base)
            if cfg.elastic_probability and rng.random()<cfg.elastic_probability:
                alpha = .06*np.min(shape*physical)
                sigma = np.maximum(.5,max(max(physical),.08*np.min(shape*physical))/physical)
                for d in range(len(shape)):
                    noise = gaussian_filter(rng.standard_normal(tuple(shape)).astype(np.float32),sigma)
                    centered[d] += noise*(alpha/physical[d]/max(1e-6,np.abs(noise).max()))
            if cfg.affine_probability and rng.random()<cfg.affine_probability:
                angle = np.deg2rad(rng.uniform(*cfg.rotation_degrees))
                zoom = 1. if len(shape)==3 and cfg.jitter_distribution=="log_uniform_mixture" else rng.uniform(*cfg.scale_range)
                y,x = centered[-2:]
                centered[-2:] = [zoom*(np.cos(angle)*y+np.sin(angle)*x*shape[-2]/shape[-1]),
                                  zoom*(np.cos(angle)*x-np.sin(angle)*y*shape[-1]/shape[-2])]
            if shape[-2]==shape[-1] and rng.random()<cfg.rotate90_probability:
                for _ in range(rng.integers(4)):
                    y,x = centered[-2:]
                    centered[-2:] = [x,-y]
            for d in range(len(shape)):
                if rng.random()<cfg.flip_probability:
                    centered[d] *= -1
        coords = [c*(e/n/s)+mid-.5 for c,e,n,s,mid in zip(centered,extent,shape,scale,self.native_bounds.mean(axis=1))]
        real = np.ones(tuple(shape),bool)
        held = np.zeros_like(real)
        for c,n in zip(coords,native):
            real &= (c>=-.5)&(c<n-.5)
        for box in self.held:
            touches = np.ones_like(real)
            for c,(lo,hi) in zip(coords,box):
                touches &= (c>lo-1)&(c<hi)
            held |= touches
        if not real.any() or 10*np.count_nonzero(real&held)>np.count_nonzero(real):
            raise EmptyPatchError("Crop exceeds the permitted validation contact or has no real support")
        lo = [max(0,int(np.floor(c[real].min()))) for c in coords]
        hi = [min(n,int(np.ceil(c[real].max()))+1) for c,n in zip(coords,native)]
        region = tuple(slice(a,b) for a,b in zip(lo,hi))
        local = [c-a for c,a in zip(coords,lo)]
        raw = image.source[(slice(None),*region)]
        pixels = np.stack([map_coordinates(c,local,order=1,mode="nearest",prefilter=False) for c in raw])
        labels = mask.source[region][tuple(np.clip(np.floor(c+.5).astype(np.intp),0,b-a-1)
                                          for c,a,b in zip(local,lo,hi))]
        labels[~real | held] = 0
        pixels[:,~real] = 0
        if metadata is not None:
            metadata["object_diameter_px"] = (object_diameter or .25*min(shape[-2:])) * np.sqrt(
                np.prod(shape[-2:]*scale[-2:]/extent[-2:]))
        return pixels,labels,real & ~held,real
