import argparse
import json
import time
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, snapshot_download

REQUIRED = (
    "master_index.parquet",
    "observation.eeg_raw.parquet",
    "observation.chest_pose.parquet",
    "observation.left_wrist_pose.parquet",
    "observation.right_wrist_pose.parquet",
)
KEEP_ALWAYS = ("meta",)
WINDOW = 120
STRIDE = 30
EDGE_GUARD = 30

DEFAULT_ROOT = Path("./")
MANIFEST = "download_manifest.json"


def complete_episodes(files):
    episodes = {}
    for path in files:
        if not path.startswith("data/") or path.count("/") != 3:
            continue
        directory, name = path.rsplit("/", 1)
        episodes.setdefault(directory, set()).add(name)
    return {
        directory: sorted(names & set(REQUIRED))
        for directory, names in episodes.items()
        if all(name in names for name in REQUIRED)
    }


def patterns_for(episodes):
    patterns = [f"{keep}/*" for keep in KEEP_ALWAYS]
    patterns += [f"annotation/{Path(d).name}_structured.json" for d in episodes]
    patterns += [
        f"{directory}/{name}" for directory, names in episodes.items() for name in names
    ]
    return patterns


def plan_repo(api, repo):
    files = api.list_repo_files(repo, repo_type="dataset")
    episodes = complete_episodes(files)
    return episodes, patterns_for(episodes)


def repo_bytes(api, repo, patterns):
    total = 0
    for entry in api.list_repo_tree(
        repo, repo_type="dataset", recursive=True, expand=True
    ):
        path = entry.path
        if any(
            path == pattern or path.startswith(pattern.rstrip("*"))
            for pattern in patterns
        ):
            total += getattr(entry, "size", 0) or 0
    return total


def discover(api):
    repos, checked = [], 0
    for entry in api.list_datasets(author="HumanCOIN", limit=1000):
        name = entry.id.split("/")[1]
        if not name.startswith("l3_") or "eeg128" not in name:
            continue
        checked += 1
        files = api.list_repo_files(entry.id, repo_type="dataset")
        if not any(path.endswith("observation.chest_pose.parquet") for path in files):
            continue
        if not complete_episodes(files):
            continue
        repos.append(name)
    print(f"discover: {len(repos)} usable repos out of {checked} L3 eeg128 candidates")
    return sorted(repos)


def verify(root):
    repos, episodes, incomplete, windows = 0, 0, 0, 0
    for repo in sorted(
        p for p in root.iterdir() if (p / "meta" / "info.json").is_file()
    ):
        repos += 1
        for ep in sorted(repo.glob("data/chunk-*/*")):
            missing = [name for name in REQUIRED if not (ep / name).is_file()]
            if missing:
                incomplete += 1
                continue
            episodes += 1
            frames = len(
                pd.read_parquet(ep / "master_index.parquet", columns=["timestamp"])
            )
            windows += len(range(EDGE_GUARD, frames - WINDOW - EDGE_GUARD + 1, STRIDE))
    print(
        f"{repos} repos · {episodes} usable episodes · {incomplete} incomplete · {windows:,} windows"
    )
    return windows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--list", type=Path, default=None)
    parser.add_argument("--repos", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    if args.verify:
        verify(root)
        return

    api = HfApi()

    listing = args.list or (root / "repos.txt")
    if args.discover:
        repos = discover(api)
        listing.write_text("\n".join(repos) + "\n")
        print(f"wrote {listing}")
    else:
        repos = [
            line.strip() for line in listing.read_text().splitlines() if line.strip()
        ]

    if args.repos:
        wanted = set(args.repos)
        repos = [repo for repo in repos if repo in wanted]
        if not repos:
            raise SystemExit("none of the requested repos are in the list")

    manifest, total_bytes, total_episodes = {}, 0, 0
    path = root / MANIFEST
    if path.is_file():
        manifest = json.loads(path.read_text())
    started = time.time()

    for index, repo in enumerate(repos, 1):
        episodes, patterns = plan_repo(api, f"HumanCOIN/{repo}")
        if args.limit:
            episodes = dict(sorted(episodes.items())[: args.limit])
            patterns = patterns_for(episodes)
        if not episodes:
            print(f"[{index}/{len(repos)}] {repo}: no complete episodes, skipped")
            continue

        size = repo_bytes(api, f"HumanCOIN/{repo}", patterns) if args.dry_run else 0
        total_bytes += size
        total_episodes += len(episodes)

        if args.dry_run:
            print(
                f"[{index}/{len(repos)}] {repo}: {len(episodes)} episodes, {size / 1e6:.1f} MB"
            )
            manifest[repo] = {"episodes": len(episodes), "bytes": size}
            continue

        snapshot_download(
            repo_id=f"HumanCOIN/{repo}",
            repo_type="dataset",
            local_dir=root / repo,
            allow_patterns=patterns,
            max_workers=args.workers,
        )
        print(
            f"[{index}/{len(repos)}] {repo}: {len(episodes)} episodes done in {time.time() - started:.1f}s"
        )

        manifest[repo] = {"episodes": len(episodes)}

    if not args.dry_run:
        (root / MANIFEST).write_text(json.dumps(manifest, indent=2))
        print(f"wrote {root / MANIFEST}")

    print(
        f"total: {len(manifest)} repos · {total_episodes} episodes · {total_bytes / 1e9:.1f} GB"
        + (" (dry run, nothing downloaded)" if args.dry_run else "")
    )


if __name__ == "__main__":
    main()
