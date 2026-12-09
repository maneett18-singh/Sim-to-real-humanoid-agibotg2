"""Select replayable reset scenes from the 97 iDP3 training demonstrations."""
import json
from pathlib import Path

import numpy as np
import zarr


def choose_training_scenes(dataset, count, seed, *, split=None, include_regression=False):
    root = zarr.open(str(dataset), mode="r")
    sources = root.attrs["source_episodes"]
    if not root.attrs.get("complete") or len(sources) != 97:
        raise ValueError("Expected the completed 97-scene iDP3 training export")
    records = []
    for source in sources:
        folder = Path(source)
        sample = json.loads((folder / "sample.json").read_text())
        family = sample["family"]
        span, height = sample["span_scale"], sample["height_scale"]
        # Sharing the part count keeps Isaac Lab's batched rigid-body views
        # rectangular while the bin, layout, pose, mass and cameras can vary.
        if len(sample["parts"]) != 7 or family not in ("original", "nvidia"):
            continue
        if not (.85 <= span <= 1.15 and .85 <= height <= 1.15):
            raise ValueError(f"Scene outside the training size bands: {folder}")
        records.append({
            "reference": str(folder), "family": family,
            "span_m": .594 * span, "height_m": .22 * height,
            "empty_mass_kg": sample["bin_mass_kg"], "part_count": 7,
            "scenario": sample["scenario_id"],
        })
    rng = np.random.default_rng(seed)
    families = ["original", "nvidia"]
    if seed % 2:
        families.reverse()
    selections = {}
    for i, family in enumerate(families):
        pool = sorted((record for record in records if record["family"] == family),
                      key=lambda record: (record["span_m"], record["height_m"]))
        # Reserve four scenes per family, spaced across the original size band.
        if split is not None:
            if len(pool) < 5:
                raise ValueError(f"Not enough eligible {family} references for a split")
            held = set(np.linspace(0, len(pool)-1, 4, dtype=int))
            regression = next((index for index, record in enumerate(pool)
                               if Path(record["reference"]).name == "episode_000044"), None)
            if regression is not None and regression not in held:
                held.remove(min(held, key=lambda index: abs(index-regression)))
                held.add(regression)
            pool = [record for index, record in enumerate(pool)
                    if (index in held) == (split == "evaluation")]
        quota = (count + 1 - i) // 2
        if quota > len(pool):
            raise ValueError(f"Only {len(pool)} suitable {family} scenes")
        selected = [rng.choice(group, size=1)[0] for group in
                    np.array_split(np.asarray(pool, dtype=object), quota)] if quota else []
        if include_regression and family == "nvidia" and quota:
            regression = next(record for record in pool if Path(record["reference"]).name == "episode_000044")
            if regression not in selected:
                selected[0] = regression
        selections[family] = iter(selected)
    return [next(selections[families[i % 2]]) for i in range(count)]
