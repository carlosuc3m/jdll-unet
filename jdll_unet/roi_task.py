"""Interpret ROI identity once per U-Net run. Validation never chooses the task or class vocabulary."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from jdll_roi import indexed, open_index

from .errors import DatasetError

INSTANCE = "instance_friendly"
BINARY = "binary_semantic"
CLASSES = "multiclass_semantic"
OBJECT = re.compile(r"(cell|object|instance|label|roi)[ _-]*(\d+)", re.I)
CLASS = re.compile(r"class[ _-]*(\d+)", re.I)


def name(obj):
    return obj["name"].strip().casefold()


def class_id(obj):
    m = CLASS.fullmatch(name(obj))
    if "class_id" in obj:
        if m and int(m[1]) != obj["class_id"]:
            raise DatasetError(f"ROI {obj['name']!r} contradicts its stored class ID {obj['class_id']}")
        value = obj["class_id"]
    elif m:
        value = int(m[1])
    else:
        return None
    if type(value) is not int or not 1 <= value <= np.iinfo(np.int32).max:
        raise DatasetError(f"ROI {obj['name']!r} has invalid foreground class ID {value}")
    return value


def xml_task(images):
    images = [group for group in images if group]
    objects = [o for group in images for o in group]
    if not objects:
        raise DatasetError("No annotated training ROIs")
    ids = [class_id(o) for o in objects]
    if any(i is not None for i in ids):
        if None in ids:
            raise DatasetError("Some ROIs have explicit class IDs and others have only names. Supply classes.json.")
        return (BINARY if len(set(ids)) == 1 else CLASSES), "explicit ROI class IDs"
    sequences, pairs = defaultdict(set), Counter()
    numbered = 0
    for group in images:
        here = defaultdict(set)
        for obj in group:
            m = OBJECT.fullmatch(name(obj))
            if m:
                here[m[1]].add(int(m[2]))
        for prefix, numbers in here.items():
            sequences[prefix].update(numbers)
            pairs[prefix] += len(numbers) >= 2
            numbered += len(numbers)
    if numbered >= 0.9 * len(objects) and any(len(seq) >= 4 or pairs[p] >= 2 for p, seq in sequences.items()):
        return INSTANCE, "numbered object names"
    vocabularies = [{name(o) for o in group} for group in images]
    if all(len(v) == 1 for v in vocabularies):
        single = sum(len(g) == 1 for g in images)
        binary = len(objects) < 5 if len(images) == 1 else single >= 0.6 * len(images)
        return BINARY if binary else INSTANCE, f"{single} of {len(images)} nonempty images contain one ROI"
    frequency = Counter(n for labels in vocabularies for n in labels if n and not OBJECT.fullmatch(n))
    recurring = {n for n, k in frequency.items() if k >= 2}
    covered = sum(name(o) in recurring for o in objects)
    if len(recurring) >= 2 and covered >= 0.8 * len(objects):
        return CLASSES, f"{covered}/{len(objects)} ROIs carry recurring class names"
    diverse = sum(
        len(group) >= 10 and len(labels) >= 0.8 * len(group) for group, labels in zip(images, vocabularies, strict=True)
    )
    if diverse >= 0.6 * len(images):
        return INSTANCE, f"{diverse}/{len(images)} images have at least ten ROIs with at least 80% distinct names"
    reason = (
        f"only {next(iter(recurring))!r} recurs across training images"
        if len(recurring) == 1
        else "ROI names identify individual objects"
    )
    return INSTANCE, reason + ". To train semantic classes, add classes.json to the dataset root"


def declared_classes(path):
    def unique(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError(f"duplicate class ID {k!r}")
            result[k] = v
        return result

    try:
        payload = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
        values = payload.get("classes", payload.get("labels", payload)) if isinstance(payload, dict) else payload
        if isinstance(values, dict):
            entries = [(int(k), v) for k, v in values.items()]
        elif isinstance(values, list) and all(isinstance(v, dict) for v in values):
            entries = [(v["id"], v["name"]) for v in values]
        elif isinstance(values, list) and all(type(v) is int for v in values):
            entries = [(v, str(v)) for v in values]
        elif isinstance(values, list) and values and all(isinstance(v, str) for v in values):
            first = 0 if values[0].strip().casefold() in {"bg", "background"} else 1
            entries = list(enumerate(values, first))
        else:
            raise ValueError("expected class IDs mapped to names, or an ordered list of classes")
        result = {}
        for key, value in entries:
            if (
                type(key) is not int
                or key < 0
                or key > np.iinfo(np.int32).max
                or not isinstance(value, str)
                or not value.strip()
            ):
                raise ValueError(f"invalid class entry {key!r}: {value!r}")
            if key in result or value.strip().casefold() in result.values():
                raise ValueError(f"duplicate class ID/name {key}: {value}")
            result[key] = value.strip().casefold()
        result.pop(0, None)
        if not result:
            raise ValueError("no foreground classes")
        return result
    except (KeyError, TypeError, ValueError) as exc:
        raise DatasetError(f"Invalid {path}: {exc}") from exc


def configure_roi_task(train, val, root, reader, requested, emit, dimensions, *, output_dir=None):
    from .geometry import inspect_pair
    from .task_detect import detect_task_from_pairs

    root = Path(root)
    path = root / "classes.json"
    annotated = [p for p in [*train, *val] if indexed(p.mask)]
    if not annotated and not path.is_file():
        return None
    classes = declared_classes(path) if path.is_file() else {}
    dense = [p for p in train if not indexed(p.mask)]
    roi_train = [open_index(p.mask).objects for p in train if indexed(p.mask)]
    if classes:
        task = BINARY if len(classes) == 1 else CLASSES
        reason = f"declared class mapping {path}"
    elif requested not in ("auto", None):
        task = {"objects": INSTANCE, "classes": CLASSES}.get(requested, requested)
        reason = "configured training task"
    else:
        task = None
        if dense:
            reviewed = [inspect_pair(p, reader=reader)[0] for p in dense]
            result = detect_task_from_pairs(
                reviewed, root, dimensions=dimensions, preparation=reader.session.annotations
            )
            if any(p.label_values for p in reviewed):
                if not result["ambiguous"]:
                    task = result["task"]
                elif max(len(p.label_values) for p in reviewed) >= 10:
                    task = INSTANCE
            reason = "dense training labels"
        if task is None:
            task, reason = xml_task(roi_train)
    if annotated and task == CLASSES and not classes and any(not indexed(p.mask) for p in [*train, *val]):
        raise DatasetError(
            f"Mixed semantic raster/ROI training requires {root / 'classes.json'} to match class names to IDs"
        )
    if classes:
        for pair in [*train, *val]:
            if not indexed(pair.mask):
                info = inspect_pair(pair, reader=reader)[0]
                unknown = set(info.label_values) - classes.keys()
                if unknown:
                    raise DatasetError(f"{pair.mask} contains IDs {sorted(unknown)} missing from {path}")
    names = {v: k for k, v in classes.items()}
    if task == CLASSES and not classes:
        objects = [o for group in roi_train for o in group]
        ids = {class_id(o) for o in objects}
        if ids == {None}:
            names = {n: i for i, n in enumerate(sorted({name(o) for o in objects}), 1)}
        else:
            classes = {i: str(i) for i in ids if i is not None}
    for pair in annotated:
        index = open_index(pair.mask)
        lookup = index.default.copy()
        for i, o in enumerate(index.objects, 1):
            if task == INSTANCE:
                continue
            explicit = class_id(o)
            value = explicit if explicit is not None else names.get(name(o))
            if classes and (
                value not in classes or (explicit is not None and name(o) in names and names[name(o)] != explicit)
            ):
                raise DatasetError(f"{index.source}: ROI {o['name']!r} class ID {explicit} disagrees with {path}")
            if task == CLASSES and value is None:
                raise DatasetError(
                    f"{index.source}: unknown ROI class {o['name']!r}. Supply a dataset-root classes.json"
                )
            lookup[i] = 1 if task == BINARY else value
        index.check_exclusive(lookup)
        reader.session.roi_values[str(pair.mask)] = lookup
    if output_dir is not None and (classes or names):
        mapping = classes or {key: label for label, key in names.items()}
        target = Path(output_dir) / "classes.json"
        if target.resolve() != path.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file():
                target.write_bytes(path.read_bytes())
            else:
                target.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    emit("message", message=f"U-Net selected {task.replace('_', ' ')}: {reason}.")
    return task
