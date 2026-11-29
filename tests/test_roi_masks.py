"""Round-trip sparse supervision, including a fully occluded object and arbitrary crop boundaries."""

import json
import struct

import numpy as np
import pytest
import tifffile

from jdll_roi import open_index
from jdll_unet.geometry import DomainReader, inspect_pair
from jdll_unet.image_reading import image_reading_session
from jdll_unet.io import ImageMaskPair
from jdll_unet.roi_task import BINARY, CLASSES, INSTANCE, configure_roi_task, xml_task


def fixture(directory, stem, name_masks):
    shape = name_masks[0][1].shape
    image = directory / (stem + ".tif")
    tifffile.imwrite(
        image,
        np.random.default_rng(42).integers(0, 200, shape, dtype=np.uint16),
        photometric="minisblack",
        metadata={"axes": "ZYX"[-len(shape) :]},
    )
    path = directory / (stem + ".jroi")
    source = directory / (stem + ".xml")
    source.write_text("<root/>")
    objects, runs = [], []
    for i, (name, mask) in enumerate(name_masks, 1):
        start = len(runs)
        for z, plane in enumerate(mask if mask.ndim == 3 else mask[None]):
            for y, row in enumerate(plane):
                ends = np.flatnonzero(np.diff(np.r_[False, row, False]))
                for a, b in zip(ends[::2], ends[1::2]):
                    runs.append((z, y, int(a), int(b), i))
        objects.append({"name": name, "runs": len(runs) - start})
    header = json.dumps(dict(shape=list(shape), source=str(source), objects=objects)).encode()
    height = shape[-2]
    row_count = int(np.prod(shape[:-1]))
    rows = [[] for _ in range(row_count)]
    for i, (z, y, x, end, obj) in enumerate(runs):
        rows[z * height + y].append((x, end, i))
    offsets = [0]
    indices = []
    for row in rows:
        max_end = 0
        for _, end, i in sorted(row):
            max_end = max(max_end, end)
            indices.append((i, max_end))
        offsets.append(len(indices))
    with path.open("wb") as stream:
        stream.write(b"JDROI001" + struct.pack(">I", len(header)) + header)
        for values in [runs, offsets, indices]:
            stream.write(np.array(values, dtype="<i4").tobytes())
    return ImageMaskPair(image, path, stem)


@pytest.fixture(autouse=True)
def close_maps():
    yield
    open_index.cache_clear()


def test_rle_crops_statistics_and_nested_memberships(tmp_path):
    a = np.zeros((31, 43), bool)
    a[5:25, 3:33] = True
    b = np.zeros_like(a)
    b[10:14, 12:19] = True
    pair = fixture(tmp_path, "nested", [("a", a), ("b", b)])
    idx = open_index(pair.mask)
    with pytest.raises(ValueError, match="overlapping ROIs"):
        idx.check_exclusive()
    values = np.array([0, 1, 1], np.int32)
    idx.check_exclusive(values)
    assert idx.statistics(lookup=values).objects[1].count == a.sum()
    np.testing.assert_array_equal(idx.read((slice(9, 19), slice(11, 21)), only=1), a[9:19, 11:21])
    points = idx.patch_memberships(np.indices(a.shape), np.ones_like(a))
    for i, mask in enumerate((a, b), 1):
        np.testing.assert_array_equal(np.sort(points[i]), np.flatnonzero(mask))
    np.testing.assert_array_equal(idx.covariances(False)[2], np.cov(np.array(np.nonzero(b))))


def test_3d_reads_one_patch_and_counts_one_volume(tmp_path):
    a = np.zeros((4, 27, 35), bool)
    a[1:4, 4:16, 8:18] = True
    pair = fixture(tmp_path, "volume", [("object", a)])
    idx = open_index(pair.mask)
    region = ((2, 4), (0, 10), (10, 18))
    selection = tuple(slice(a, b) for a, b in region)
    np.testing.assert_array_equal(idx.read(selection), a[selection])
    from jdll_unet.planning import resample_mask
    for spacing in ((1, 3, 2), (1, 1, 1), (.25, .08, .2)):
        expected = resample_mask(a[selection], spacing, (1, 1, 1))
        assert idx.has_resampled_foreground(region, spacing, (1, 1, 1)) == expected.any()
    stats = idx.statistics(region)
    assert len(stats.objects) == 1
    assert stats.objects[1].count == np.count_nonzero(a[selection])
    np.testing.assert_array_equal(np.sort(stats.foreground_indices), np.flatnonzero(a[selection]))


def test_naming_thresholds():
    def task(groups):
        return xml_task([[{"name": name} for name in group] for group in groups])[0]

    assert task([["cell"]] * 9 + [["cell"] * 70]) == BINARY
    assert task([["cell"]] * 9 + [[f"Label {i}" for i in range(70)]]) == INSTANCE
    assert task([["nucleus"] * 10] * 4 + [["nucleus"] * 9 + ["check later"]]) == INSTANCE
    assert task([["tumor"] * 19 + ["no tumor"], ["tumor", "no tumor"]]) == CLASSES
    assert task([["Class 1", "Class2"]] * 6) == CLASSES
    assert task([["Label 1", "Label 4"]] * 2) == INSTANCE
    assert task([["a"]] * 3 + [["a", "a"]] * 2) == BINARY
    assert task([[""] * 5]) == INSTANCE
    assert task([[""] * 4]) == BINARY


def test_mixed_requires_authoritative_mapping(tmp_path):
    masks = []
    for i in range(2):
        a = np.zeros((32, 32), bool)
        a[2 + i * 12 : 8 + i * 12, 4:19] = True
        masks.append(a)
    roi = fixture(tmp_path, "roi", list(zip(["liver", "tumor"], masks)))
    image = tmp_path / "other.tif"
    target = tmp_path / "mask.tif"
    tifffile.imwrite(image, np.zeros((32, 32), np.uint16))
    tifffile.imwrite(target, masks[0].astype(np.uint16) + 2 * masks[1])
    dense = ImageMaskPair(image, target, "other")
    with image_reading_session() as session:
        reader = DomainReader(session=session)
        with pytest.raises(ValueError, match="classes.json"):
            configure_roi_task([dense, roi], [], tmp_path, reader, "auto", lambda *a, **kw: None, "2d")
        (tmp_path / "classes.json").write_text('{"1":"tumor","2":"liver"}')
        task = configure_roi_task([dense, roi], [], tmp_path, reader, "auto", lambda *a, **kw: None, "2d")
        assert task == CLASSES
        verified, _ = inspect_pair(roi, reader=reader)
        assert verified.label_values == (1, 2)
        np.testing.assert_array_equal(reader.read(roi.mask, role="mask"), 2 * masks[0] + masks[1])
        (tmp_path / "classes.json").write_text('{"1":"tumor","2":"kidney"}')
        with pytest.raises(ValueError, match="liver"):
            configure_roi_task([dense], [roi], tmp_path, reader, "auto", lambda *a, **kw: None, "2d")
