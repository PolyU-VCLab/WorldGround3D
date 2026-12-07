"""``python -m evalkit``: inspect, download and verify WorldGround3D-Bench data."""

from __future__ import annotations

import argparse
import json
import os

from .benchmarks import BENCHMARKS, DEFAULT_ROOT, PROMPTS, REPO_ID, download, standard_suite, verify


def _root(value):
    return value or os.environ.get("DATA_ROOT") or str(DEFAULT_ROOT)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="python -m evalkit", description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="Benchmarks, prompts, metrics and the standard seven-task suite")

    fetch = sub.add_parser("download", help=f"Download benchmarks from {REPO_ID} (only the media they use)")
    fetch.add_argument("benchmarks", nargs="*", metavar="BENCHMARK", help=f"{', '.join(BENCHMARKS)} (default: all)")
    fetch.add_argument("--data-root")
    fetch.add_argument("--revision")
    fetch.add_argument("--depth", action="store_true", help="also fetch depth shards (not needed for RGB-only eval)")

    check = sub.add_parser("verify", help="Check local files against MANIFEST.json")
    check.add_argument("benchmarks", nargs="*", metavar="BENCHMARK", help="default: all")
    check.add_argument("--data-root")

    sources = sub.add_parser("sources", help="Per-source frames/objects of the local detection benchmarks")
    sources.add_argument("--data-root")

    assets = sub.add_parser("build-omni3d-assets", help="Rebuild official Omni3D GT JSON and query manifest")
    assets.add_argument("--data-root")
    assets.add_argument("--out-root", required=True)
    assets.add_argument("--overwrite", action="store_true")
    return root


def main() -> None:
    args = parser().parse_args()
    if args.command == "list":
        payload = {"repo_id": REPO_ID, "prompts": PROMPTS,
                   "benchmarks": {b.name: {"prompts": b.prompts, "standard_prompts": b.standard_prompts,
                                           "sources": b.sources, "metrics": b.metrics}
                                  for b in BENCHMARKS.values()},
                   "standard_suite": [f"{name}/{prompt}" for name, prompt in standard_suite()]}
    elif args.command == "download":
        root = download(_root(args.data_root), args.benchmarks or None, revision=args.revision,
                        depth=args.depth)
        payload = verify(root, args.benchmarks or None, depth=args.depth)
    elif args.command == "verify":
        payload = verify(_root(args.data_root), args.benchmarks or None)
    elif args.command == "sources":
        from .catalog import EvalCatalog
        payload = EvalCatalog.load(_root(args.data_root)).as_dict()
    else:
        from .omni3d import build_omni3d_assets
        payload = build_omni3d_assets(_root(args.data_root), args.out_root, overwrite=args.overwrite)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
