# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Validate a WorldGround3D data recipe against a local data package."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from vlmdet3d_vl.data.frozen_records import resolve_indexed_path
from vlmdet3d_vl.data.multiformat_recipe import read_recipe, recipe_size


def _resolve_recipe(spec: str, repo_root: Path) -> Path:
    shortcut = repo_root / "recipes" / f"{spec}.json"
    if shortcut.is_file():
        return resolve_indexed_path(shortcut)
    path = Path(spec).expanduser()
    if not path.is_absolute() and (repo_root / path).exists():
        return resolve_indexed_path(repo_root / path)
    return resolve_indexed_path(path)


def _check_frozen_partitions(dataset):
    checks = []
    for group, row in dataset.store.receipt["first_rows"].items():
        item = dataset.store[row]
        assert group == "|".join((item["source"], item["split"], item["task"])), (group, row)
        reader = dataset.media_reader(item)
        assert reader.payload(item["record"]["media"]["rgb"]), (group, row)
        checks.append(dict(source=item["source"], split=item["split"], task=item["task"],
                           samples=dataset.store.receipt["counts"][group]))
    return checks


def _check_mixture_partitions(mixed):
    checks = []
    for child, _ in mixed.children:
        for i, entry in enumerate(child.entries):
            reader, sel = child._reader(i)
            for index in [0, len(sel) // 2, len(sel) - 1]:
                record = reader.sample(
                    int(sel[index]),
                    decode_rgb=False,
                    decode_depth=False,
                    decode_depth_dense=False,
                )
                assert record["annotation"]["source"] == entry["source"]
            checks.append(
                dict(
                    source=entry["source"],
                    split=entry["split"],
                    task=child.task,
                    queries=len(sel),
                )
            )
            reader.close()
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipe",
        default=os.environ.get("WORLDGROUND3D_TRAINING_META")
        or os.environ.get("RECIPE")
        or "main",
        help="Recipe shortcut ('main', 'ablation', 'stage2') or path to a recipe JSON.",
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("GROUNDING_TRAINING_DATA_ROOT"),
        help="Local GroundVerse3D training data root (optional for metadata-only checks).",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Only validate recipe schema and budget consistency without opening data shards.",
    )
    args = parser.parse_args()

    recipe_path = _resolve_recipe(args.recipe, REPOSITORY_ROOT)
    recipe = read_recipe(recipe_path)
    total_rows = recipe_size(recipe)

    budget_info = recipe.get("budget")
    if budget_info and int(budget_info["padded_rows"]) != total_rows:
        raise AssertionError(
            f"Recipe row count {total_rows} != budget.padded_rows ({budget_info['padded_rows']})"
        )

    if args.metadata_only or not args.data_root:
        print(
            json.dumps(
                {
                    "status": "passed",
                    "mode": "metadata_only",
                    "recipe": str(recipe_path),
                    "total_rows": total_rows,
                    "budget_checked": bool(budget_info),
                },
                indent=2,
            )
        )
        return

    data_root = Path(args.data_root).expanduser().resolve()
    sys.path.insert(0, str(data_root))
    from vlmdet3d_vl.data.multiformat_worldground3d_dataset import build_multiformat_worldground3d_dataset

    dataset = build_multiformat_worldground3d_dataset(
        meta_path=recipe_path,
        qwen_model_id="unused",
        data_root=data_root,
        processor=object(),
    )
    assert len(dataset) == total_rows, (len(dataset), total_rows)
    checks = _check_frozen_partitions(dataset) if recipe.get("_frozen") else _check_mixture_partitions(dataset)
    print(
        json.dumps(
            {
                "status": "passed",
                "mode": "full",
                "recipe": str(recipe_path),
                "total_rows": total_rows,
                "entries": len(checks),
                "checks": checks,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
