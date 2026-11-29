"""Indexed object runs shared by the DeepIcy training backends. All bounds are half-open."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit


@dataclass(frozen=True, slots=True)
class LabelRegion:
    count: int
    bounds: tuple[tuple[int, int], ...]

    def touches_border(self, shape: tuple[int, ...]) -> bool:
        return any(start == 0 or end == size for (start, end), size in zip(self.bounds, shape, strict=True))


@dataclass(frozen=True, slots=True)
class MaskAnalysis:
    shape: tuple[int, ...]
    objects: dict[int, LabelRegion]
    planes: tuple[dict[int, LabelRegion], ...]
    foreground_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.uint32), compare=False)

    @property
    def labels(self) -> tuple[int, ...]:
        return tuple(sorted(self.objects))

    @property
    def plane_positive_counts(self) -> tuple[int, ...]:
        return tuple(sum(region.count for region in plane.values()) for plane in self.planes)


@njit(cache=True)
def _paint(runs, offsets, index, lookup, height, starts, sizes, only):
    z0, y0, x0 = starts
    d, h, w = sizes
    result = np.zeros((d, h, w), np.int32)
    for z in range(d):
        for y in range(h):
            row = (z + z0) * height + y + y0
            lo, end = offsets[row], offsets[row + 1]
            hi = end
            while lo < hi:
                mid = (lo + hi) // 2
                if index[mid, 1] <= x0:
                    lo = mid + 1
                else:
                    hi = mid
            for pos in range(lo, end):
                run = runs[index[pos, 0]]
                if run[2] >= x0 + w:
                    break
                if only and run[4] != only:
                    continue
                value = lookup[run[4]]
                if value:
                    result[z, y, max(0, run[2] - x0) : min(w, run[3] - x0)] = value
    return result


@njit(cache=True)
def _conflict(runs, offsets, index, lookup):
    for row in range(len(offsets) - 1):
        end, previous = 0, 0
        for pos in range(offsets[row], offsets[row + 1]):
            r = runs[index[pos, 0]]
            obj = r[4]
            if lookup[obj] == 0:
                continue
            if r[2] < end and lookup[obj] != lookup[previous]:
                return previous, obj
            if r[3] >= end:
                end, previous = r[3], obj
    return 0, 0


@njit(cache=True)
def _memberships(runs, offsets, index, ys, xs, positions):
    ids, pixels = [], []
    for p in positions:
        y, x = ys[p], xs[p]
        lo, end = offsets[y], offsets[y + 1]
        hi = end
        while lo < hi:
            mid = (lo + hi) // 2
            if index[mid, 1] <= x:
                lo = mid + 1
            else:
                hi = mid
        for i in range(lo, end):
            run = runs[index[i, 0]]
            if run[2] > x:
                break
            if run[3] > x:
                ids.append(run[4])
                pixels.append(p)
    return np.asarray(ids, dtype=np.int64), np.asarray(pixels, dtype=np.int64)


def indexed(path):
    return Path(path).suffix.lower() == ".jroi"


@lru_cache(maxsize=24)
def open_index(path):
    return RoiIndex(Path(path))


def annotation_source(path):
    return open_index(path).source if indexed(path) else Path(path)


class RoiIndex:
    def __init__(self, path):
        self.path = path
        with path.open("rb") as stream:
            if stream.read(8) != b"JDROI001":
                raise ValueError(f"Invalid annotation index: {path}")
            (length,) = struct.unpack(">I", stream.read(4))
            header = json.loads(stream.read(length))
            offset = stream.tell()
        self.source = Path(header["source"])
        self.objects = header["objects"]
        self.shape = tuple(header["shape"])
        self.shape3 = (1, *self.shape) if len(self.shape) == 2 else self.shape
        self.default = np.arange(len(self.objects) + 1, dtype=np.int32)
        self.starts = np.r_[0, np.cumsum([int(obj["runs"]) for obj in self.objects], dtype=np.int64)]
        count = int(self.starts[-1])

        def table(shape):
            nonlocal offset
            size = math.prod(shape)
            data = (
                np.memmap(path, mode="r", offset=offset, shape=shape, dtype="<i4")
                if size
                else np.empty(shape, np.int32)
            )
            offset += 4 * size
            return data

        self.runs = table((count, 5))
        self.rows = table((math.prod(self.shape3[:2]) + 1,))
        self.index = table((count, 2))
        if offset != path.stat().st_size or self.rows[-1] != count:
            raise ValueError(f"Incomplete annotation index for {self.source}")

    def check_exclusive(self, lookup=None):
        a, b = _conflict(self.runs, self.rows, self.index, self.default if lookup is None else lookup)
        if a:
            raise ValueError(
                f"{self.source}: overlapping ROIs {a} ({self.objects[a - 1]['name']!r}) and "
                f"{b} ({self.objects[b - 1]['name']!r}) have conflicting training labels"
            )

    def covariances(self, per_plane):
        values = {}
        for obj in range(1, len(self.starts)):
            runs = self.runs[self.starts[obj - 1] : self.starts[obj]]
            groups = np.split(runs, np.flatnonzero(np.diff(runs[:, 0])) + 1) if per_plane else [runs]
            for group in groups:
                if not len(group):
                    continue
                lengths = (group[:, 3] - group[:, 2]).astype(np.float64)
                mid = group[:, :3].astype(np.float64)
                mid[:, 2] += (lengths - 1) / 2
                mid -= np.average(mid, axis=0, weights=lengths)
                matrix = (mid.T * lengths) @ mid
                matrix[2, 2] += np.sum(lengths * (lengths**2 - 1) / 12)
                matrix /= max(1, lengths.sum() - 1)
                if per_plane:
                    values[(obj, int(group[0, 0]))] = matrix[1:, 1:]
                else:
                    values[obj] = matrix[-len(self.shape) :, -len(self.shape) :]
        return values

    def read(self, selection=None, lookup=None, only=0):
        selection = (slice(None),) * len(self.shape) if selection is None else tuple(selection)
        if len(selection) != len(self.shape):
            raise IndexError(f"Expected {len(self.shape)} spatial indices")
        slices, after = [], []
        for n, s in zip(self.shape, selection):
            if isinstance(s, (int, np.integer)):
                k = int(s) + (n if s < 0 else 0)
                if not 0 <= k < n:
                    raise IndexError(k)
                slices.append((k, k + 1))
                after.append(0)
            else:
                start, stop, step = s.indices(n)
                if step <= 0:
                    raise IndexError("ROI selections require positive strides")
                slices.append((start, max(start, stop)))
                after.append(slice(None, None, step))
        if len(slices) == 2:
            slices.insert(0, (0, 1))
            after.insert(0, 0)
        out = _paint(
            self.runs,
            self.rows,
            self.index,
            self.default if lookup is None else lookup,
            self.shape3[1],
            tuple(a for a, b in slices),
            tuple(b - a for a, b in slices),
            only,
        )
        return out[tuple(after)]

    def has_resampled_foreground(self, region, spacing, target):
        """Test the exact order-zero zoom grid without allocating a dense volume."""
        from scipy.ndimage import zoom

        bounds = region or tuple((0, n) for n in self.shape)
        axes = []
        for (start, stop), source_spacing, target_spacing in zip(bounds, spacing, target, strict=True):
            n = stop - start
            length = max(1, round(n * source_spacing / target_spacing))
            axes.append(start + zoom(np.arange(n), length / n, order=0, mode="nearest", prefilter=False))
        zs, ys, xs = axes
        for z in np.unique(zs):
            first = self.rows[z * self.shape3[1] + ys]
            last = self.rows[z * self.shape3[1] + ys + 1]
            for lo, hi in zip(first, last, strict=True):
                if lo == hi:
                    continue
                runs = self.runs[self.index[lo:hi, 0]]
                if np.any(xs.searchsorted(runs[:, 3]) > xs.searchsorted(runs[:, 2])):
                    return True
        return False

    def patch_memberships(self, coordinates, valid, region=()):
        """Object -> flat patch positions, retaining multiple memberships at the same pixel."""
        (y0, y1), (x0, x1) = region or tuple((0, n) for n in self.shape)
        ys = np.floor(coordinates[0] + 0.5).astype(np.int64).ravel() + y0
        xs = np.floor(coordinates[1] + 0.5).astype(np.int64).ravel() + x0
        keep = valid.ravel() & (ys >= y0) & (ys < y1) & (xs >= x0) & (xs < x1)
        ids, pixels = _memberships(self.runs, self.rows, self.index, ys, xs, np.flatnonzero(keep))
        if not len(ids):
            return {}
        order = np.argsort(ids, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(ids[order])) + 1)
        return {int(ids[g[0]]): pixels[g] for g in groups}

    def plane_objects(self, region=()):
        (y0, y1), (x0, x1) = region or tuple((0, n) for n in self.shape)
        for i in range(1, len(self.starts)):
            runs = self.runs[self.starts[i - 1] : self.starts[i]]
            pieces = []
            for _, y, a, b, _ in runs[(runs[:, 1] >= y0) & (runs[:, 1] < y1) & (runs[:, 2] < x1) & (runs[:, 3] > x0)]:
                base = (int(y) - y0) * (x1 - x0) - x0
                pieces.append(np.arange(base + max(x0, a), base + min(x1, b), dtype=np.int64))
            if pieces:
                yield np.concatenate(pieces)

    def holdout(self, region, minimum, fraction=0.2):
        """Choose a seam between whole objects without materializing a plane or volume."""
        analysis = self.statistics(region)
        bounds = tuple(region) or tuple((0, n) for n in self.shape)
        for axis in sorted(range(len(bounds)), key=lambda i: -analysis.shape[i] / minimum[i]):
            n = analysis.shape[axis]
            difference = np.zeros(n + 1, dtype=np.int64)
            start, end = n, 0
            for obj in analysis.objects.values():
                lo, hi = obj.bounds[axis]
                start, end = min(start, hi), max(end, lo)
                difference[lo + 1] += 1
                difference[hi] -= 1
            lo, hi = max(minimum[axis], start), min(n - minimum[axis], end)
            if lo > hi:
                continue
            choices = np.flatnonzero(np.cumsum(difference)[lo : hi + 1] == 0) + lo
            if len(choices):
                cut = bounds[axis][0] + int(choices[np.argmin(np.abs(choices - n * (1 - fraction)))])
                left, right = list(bounds), list(bounds)
                left[axis], right[axis] = (bounds[axis][0], cut), (cut, bounds[axis][1])
                return tuple(left), tuple(right)
        raise ValueError(f"No disjoint spatial holdout containing complete objects in {self.source}")

    def statistics(self, region=(), lookup=None):
        bounds = tuple(region) or tuple((0, n) for n in self.shape)
        size = tuple(b - a for a, b in bounds)
        (z0, z1), (y0, y1), (x0, x1) = ((0, 1),) + bounds if len(bounds) == 2 else bounds
        r = self.runs
        values = self.default if lookup is None else lookup
        z, y = r[:, 0], r[:, 1]
        x, end = np.maximum(r[:, 2], x0), np.minimum(r[:, 3], x1)
        keep = (z >= z0) & (z < z1) & (y >= y0) & (y < y1) & (end > x) & (values[r[:, 4]] > 0)
        z, y, x, end, ids = z[keep] - z0, y[keep] - y0, x[keep] - x0, end[keep] - x0, values[r[keep, 4]]
        # Combine coincident runs when multiple ROIs paint the same semantic class.
        if lookup is not None and len(ids):
            order = np.lexsort((x, y, z, ids))
            z, y, x, end, ids = (a[order] for a in (z, y, x, end, ids))
            z, y, x, end, ids = _union(z, y, x, end, ids)
        planes = [{} for _ in range(z1 - z0)]
        objects = {}
        if len(ids):
            order = np.lexsort((ids, z))
            starts = np.r_[0, np.flatnonzero((np.diff(ids[order]) != 0) | (np.diff(z[order]) != 0)) + 1]
            counts = np.add.reduceat((end - x)[order], starts, dtype=np.int64)
            ymin = np.minimum.reduceat(y[order], starts)
            ymax = np.maximum.reduceat(y[order], starts) + 1
            xmin = np.minimum.reduceat(x[order], starts)
            xmax = np.maximum.reduceat(end[order], starts)
            for k, i in enumerate(order[starts]):
                plane, obj = int(z[i]), int(ids[i])
                xy = ((int(ymin[k]), int(ymax[k])), (int(xmin[k]), int(xmax[k])))
                count = int(counts[k])
                planes[plane][obj] = LabelRegion(count, xy)
                box = xy if len(size) == 2 else ((plane, plane + 1), *xy)
                prev = objects.get(obj)
                if prev:
                    box = tuple((min(a, c), max(b, d)) for (a, b), (c, d) in zip(box, prev.bounds))
                    count += prev.count
                objects[obj] = LabelRegion(count, box)
        ends = np.cumsum(end - x, dtype=np.int64)
        total = int(ends[-1]) if len(ends) else 0
        ranks = np.random.default_rng(0).choice(total, min(total, 100000), replace=False)
        idx = np.searchsorted(ends, ranks, side="right")
        flat = (z[idx].astype(np.int64) * (y1 - y0) + y[idx]) * (x1 - x0) + end[idx] - (ends[idx] - ranks)
        return MaskAnalysis(size, objects, tuple(planes), flat)


@njit(cache=True)
def _union(z, y, x, end, ids):
    out = 0
    for i in range(len(ids)):
        if out and ids[out - 1] == ids[i] and z[out - 1] == z[i] and y[out - 1] == y[i] and x[i] <= end[out - 1]:
            end[out - 1] = max(end[out - 1], end[i])
        else:
            z[out], y[out], x[out], end[out], ids[out] = z[i], y[i], x[i], end[i], ids[i]
            out += 1
    return z[:out], y[:out], x[:out], end[:out], ids[:out]
