"""Profile one model or dataset in a process of its own, so the API never imports torch.

``python -m src.api.profile_worker model NAME IN_CHANS NUM_CLASSES IMG_SIZE`` prints the model
card (``ModelSpec``) as JSON, ``... dataset NAME`` prints ``[in_channels, num_classes]``,
``... catalog`` prints what the registry says of every dataset (classes, task, channels, whether it reads loose images), and
``null`` for what cannot be built. ``profiles.ProfileStore`` runs it and caches the answer.
"""
from __future__ import annotations

import dataclasses
import json
import sys


def _model(name: str, in_chans: int, num_classes: int, img_size: int):
    from src.model_profile import resolve_model_spec
    spec = resolve_model_spec(name, in_chans=in_chans, num_classes=num_classes, img_size=img_size)
    return None if spec is None else dataclasses.asdict(spec)


def _dataset(name: str):
    from src.runs.run_estimate import dataset_input
    found = dataset_input(name)
    return None if found is None else list(found)


def _catalog():
    from src.data.registry import available_datasets, get_dataset_spec
    out = {}
    for name in available_datasets():
        spec = get_dataset_spec(name)
        out[name] = {"classes": list(spec.classes), "task": spec.task,
                     "in_channels": spec.in_channels, "ordinal": spec.ordinal,
                     "loose_images": spec.image_reader is not None}
    return out


def main(argv: list[str]) -> int:
    kind, args = argv[0], argv[1:]
    if kind == "model" and len(args) == 4:
        out = _model(args[0], int(args[1]), int(args[2]), int(args[3]))
    elif kind == "dataset" and len(args) == 1:
        out = _dataset(args[0])
    elif kind == "catalog" and not args:
        out = _catalog()
    else:
        return 2
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
