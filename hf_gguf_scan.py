"""Find GGUF copies in local model folders. No downloads, uploads or cleanup."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from collections import defaultdict
from pathlib import Path

OLLAMA = re.compile(r"sha256[:-]([a-fA-F0-9]{64})")
READ_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_BINARY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
)
CHUNK = 2**20
# Windows offline, recall-on-open and recall-on-data-access attributes.
PLACEHOLDER = 0x1000 | 0x40000 | 0x400000


def hub_cache():
    """Match the Hub's cache precedence even in the standalone Python download."""
    home = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface"
    home = Path(os.getenv("HF_HOME") or home)
    return Path(
        os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or home / "hub"
    )


def ollama_models():
    default = Path.home() / ".ollama/models"
    if sys.platform.startswith("linux") and not default.is_dir():
        default = Path("/usr/share/ollama/.ollama/models")
    return Path(os.getenv("OLLAMA_MODELS") or default)


def signature(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def read_file(path, expected, *, verify=False):
    """Check the same regular file before and after the read, including EOF."""
    with os.fdopen(os.open(path, READ_FLAGS), "rb", buffering=0) as f:
        opened = os.fstat(f.fileno())
        if not stat.S_ISREG(opened.st_mode) or signature(opened) != expected:
            raise OSError("file changed before reading")
        if f.read(4) != b"GGUF":
            return None
        result = True
        if verify:
            sha = hashlib.sha256(b"GGUF")
            left = opened.st_size - 4
            while left:
                part = f.read(min(CHUNK, left))
                if not part:
                    raise OSError("file shortened while reading")
                sha.update(part)
                left -= len(part)
            if f.read(1):
                raise OSError("file grew while reading")
            result = sha.hexdigest()
        if signature(os.fstat(f.fileno())) != expected:
            raise OSError("file changed while reading")
        return result


def entries(root, kind, issue):
    """Only descend real directories. Hub snapshots name the referenced blobs."""
    stack = [root]
    while stack:
        folder = stack.pop()
        try:
            with os.scandir(folder) as listing:
                paths = sorted(listing, key=lambda e: e.name)
        except OSError as err:
            issue(folder, err)
            continue
        for item in paths:
            p = Path(item.path)
            try:
                if item.is_dir(follow_symlinks=False):
                    if (
                        os.name == "nt"
                        and item.stat(follow_symlinks=False).st_file_attributes
                        & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    ):
                        continue
                    if kind == "hub":
                        if folder == root and not p.name.startswith("models--"):
                            continue
                        if folder.parent == root and p.name != "snapshots":
                            continue
                    if (
                        kind == "ollama"
                        and folder == root
                        and p.name not in ("blobs", "manifests", "manifests-v2")
                    ):
                        continue
                    stack.append(p)
                elif (kind == "hub" and len(p.relative_to(root).parts) < 4) or (
                    kind == "ollama" and folder == root
                ):
                    continue
                elif kind == "ollama" and p.relative_to(root).parts[0] in (
                    "manifests",
                    "manifests-v2",
                ):
                    if len(p.relative_to(root).parts) == 5 and not p.name.startswith(
                        "."
                    ):
                        yield p, "manifest"
                elif p.name.lower().endswith(".gguf"):
                    yield p, "named"
                elif folder.name == "blobs" and OLLAMA.fullmatch(p.name):
                    yield p, "blob"
            except OSError as err:
                issue(p, err)


def add_manifest(root, path, labels):
    """Direct Ollama layer references only. Never open a path from the JSON."""
    meta = path.lstat()
    if getattr(meta, "st_file_attributes", 0) & PLACEHOLDER:
        raise OSError("offline or cloud placeholder")
    if not stat.S_ISREG(meta.st_mode) or meta.st_size > CHUNK:
        raise OSError("expected a regular Ollama manifest of at most 1 MiB")
    with os.fdopen(os.open(path, READ_FLAGS), "rb") as f:
        if signature(os.fstat(f.fileno())) != signature(meta):
            raise OSError("manifest changed before reading")
        try:
            data = json.loads(f.read(CHUNK + 1))
        except (ValueError, RecursionError) as err:
            raise OSError("unreadable Ollama manifest") from err
    layers = data.get("layers", []) if isinstance(data, dict) else None
    if not isinstance(layers, list):
        raise OSError("invalid Ollama layer list")
    _, host, namespace, model, tag = path.relative_to(root).parts
    label = f"{host}/{namespace}/{model}:{tag}"
    if host == "registry.ollama.ai":
        label = label.removeprefix(host + "/").removeprefix("library/")
    for layer in layers:
        digest = layer.get("digest") if isinstance(layer, dict) else None
        match = OLLAMA.fullmatch(digest) if isinstance(digest, str) else None
        if match:
            labels[root / "blobs" / ("sha256-" + match[1].lower())].add(label)


def scan(sources, verify=False):
    """Report one record per file identity, even with multiple cache references."""
    issues, roots, found = [], {}, {}
    labels = defaultdict(set)
    seen = set()

    def issue(path, error):
        issues.append({"path": str(path), "reason": str(error)})

    for path, kind in sources:
        try:
            root = path.expanduser().resolve(strict=True)
            if not root.is_dir():
                raise OSError("expected a model directory")
            roots.setdefault(root, set()).add(kind)
        except (OSError, RuntimeError) as err:
            issue(path, err)

    # A user can select the same path as an ordinary folder and an Ollama
    # store. Preserve both walks so we retain the tags and any loose GGUFs.
    for root, kind in (
        (base, kind) for base, kinds in roots.items() for kind in sorted(kinds)
    ):
        for path, category in entries(root, kind, issue):
            if (path, category) in seen:
                continue
            seen.add((path, category))
            try:
                if category == "manifest":
                    add_manifest(root, path, labels)
                    continue
                real = path.resolve(strict=True)
                if not any(real.is_relative_to(base) for base in roots):
                    raise OSError("link leaves the selected directories")
                s = real.lstat()
                if not stat.S_ISREG(s.st_mode):
                    raise OSError("expected a regular file")
                if getattr(s, "st_file_attributes", 0) & PLACEHOLDER:
                    raise OSError("offline or cloud placeholder")
                key = (s.st_dev, s.st_ino) if s.st_ino else real
                sig = signature(s)
                if key not in found:
                    if not read_file(real, sig):
                        if category == "named":
                            issue(path, "missing GGUF signature")
                        continue
                    allocated = 512 * s.st_blocks if hasattr(s, "st_blocks") else None
                    found[key] = {
                        "file": real,
                        "sig": sig,
                        "size": s.st_size,
                        "allocated": allocated,
                        "links": s.st_nlink,
                        "names": [],
                        "sha256": None,
                    }
                item = found[key]
                if sig != item["sig"]:
                    raise OSError("file changed between references")
                item["names"].append(path)
            except (OSError, RuntimeError) as err:
                issue(path, err)

    sizes = defaultdict(list)
    for item in found.values():
        sizes[item["size"]].append(item)
    files, hashes = [], defaultdict(list)
    for size, group in sorted(sizes.items(), reverse=True):
        for item in group:
            file = item["file"]
            try:
                if verify and len(group) > 1:
                    if item["allocated"] is not None and item["allocated"] < size:
                        issue(file, "sparse or compressed file, skipped full read")
                    else:
                        value = read_file(file, item["sig"], verify=True)
                        if not value:
                            raise OSError("GGUF signature changed")
                        item["sha256"] = value
            except OSError as err:
                issue(file, err)
                item["failed"] = True
    # A previous file can be replaced while we hash another, much larger file.
    for size, group in sorted(sizes.items(), reverse=True):
        for item in group:
            if item.get("failed"):
                continue
            file = item["file"]
            try:
                for path in item["names"]:
                    target = path.resolve(strict=True)
                    if (
                        not any(target.is_relative_to(base) for base in roots)
                        or signature(target.lstat()) != item["sig"]
                    ):
                        raise OSError("reference changed during scan")
            except (OSError, RuntimeError) as err:
                issue(file, err)
                continue
            if item["sha256"]:
                hashes[size, item["sha256"]].append(len(files))
            files.append(
                {
                    "path": str(file),
                    "names": sorted(map(str, item["names"])),
                    "ollama_tags": sorted(
                        {tag for p in item["names"] for tag in labels.get(p, ())}
                    ),
                    "bytes": size,
                    "allocated_bytes": item["allocated"],
                    "hard_links": item["links"],
                    "sha256": item["sha256"],
                }
            )
    groups = [
        {
            "sha256": sha,
            "bytes_each": n,
            "files": ids,
            "extra_logical_bytes": n * (len(ids) - 1),
        }
        for (n, sha), ids in hashes.items()
        if len(ids) > 1
    ]
    nbytes = sum(f["bytes"] for f in files)
    allocated = [f["allocated_bytes"] for f in files]
    return {
        "schema": "which-gguf-scan/1",
        "verify": verify,
        "roots": list(map(str, roots)),
        "paths": sum(len(f["names"]) for f in files),
        "files": files,
        "logical_bytes": nbytes,
        "allocated_bytes": sum(allocated) if None not in allocated else None,
        "same_size_files": sum(len(g) for g in sizes.values() if len(g) > 1),
        "same_size_bytes": sum(n * len(g) for n, g in sizes.items() if len(g) > 1),
        "hashed_files": sum(f["sha256"] is not None for f in files),
        "duplicate_groups": groups,
        "extra_logical_bytes": sum(g["extra_logical_bytes"] for g in groups)
        if verify
        else None,
        "issues": issues,
    }


def units(n):
    for power, label in ((30, "GiB"), (20, "MiB"), (10, "KiB")):
        if n >= 1 << power:
            return f"{n / (1 << power):,.2f} {label}"
    return f"{n:,} B"


def display(value):
    # File names can contain control characters, including newlines.
    return json.dumps(value, ensure_ascii=True)[1:-1].replace("\\\\", "\\")


def describe(f):
    name = display(f["names"][0])
    if f["ollama_tags"]:
        return display(", ".join(f["ollama_tags"])) + " · " + name
    return name


def show(report, limit):
    files = report["files"]
    print(
        f"{report['paths']} GGUF paths · {len(files)} distinct files · {units(report['logical_bytes'])} logical"
    )
    if report["allocated_bytes"] is not None:
        print(
            f"{units(report['allocated_bytes'])} in allocated blocks. Shared extents may count more than once."
        )
    if files and limit:
        print("\nLargest files")
    for f in files[:limit]:
        print(f"  {units(f['bytes']):>12}  {describe(f)}")
        if len(f["names"]) > 1:
            print(
                f"                + {len(f['names']) - 1} other paths to the same file"
            )
    if len(files) > limit:
        print(f"  {len(files) - limit} more. Use --json for all paths.")
    if report["verify"]:
        print(
            f"\nHashed {report['hashed_files']} of {report['same_size_files']} files with a size match."
        )
        for group in report["duplicate_groups"]:
            print(
                f"\n{len(group['files'])} copies · {units(group['bytes_each'])} each · SHA-256 {group['sha256']}"
            )
            for idx in group["files"]:
                print("  " + describe(files[idx]))
        print(
            f"\nVerified extra copies total {units(report['extra_logical_bytes'])} in logical size. Actual disk savings may differ."
        )
    elif report["same_size_files"]:
        print(
            f"\n{report['same_size_files']} files have a size match. Add --verify to compare SHA-256 digests "
            f"(up to {units(report['same_size_bytes'])} to read)."
        )
    for issue in report["issues"][:10]:
        print(
            f"Skipped {display(issue['path'])}: {display(issue['reason'])}",
            file=sys.stderr,
        )
    if report["issues"]:
        print(
            f"Partial result. {len(report['issues'])} issues. Use --json for details.",
            file=sys.stderr,
        )


def run(argv=None, *, hub=None):
    cli = argparse.ArgumentParser(
        prog="hf gguf scan" if hub else None, description=__doc__, allow_abbrev=False
    )
    cli.add_argument(
        "folders",
        metavar="DIR",
        nargs="*",
        type=Path,
        help="local model directories, including LM Studio",
    )
    cli.add_argument(
        "--hub",
        action="store_true",
        help="include the Hugging Face model cache (default without other sources)",
    )
    cli.add_argument(
        "--ollama",
        action="store_true",
        help="include the Ollama blob directory under OLLAMA_MODELS or the local default",
    )
    cli.add_argument(
        "--verify",
        action="store_true",
        help="stream same-size files through SHA-256, skipping sparse or compressed files",
    )
    cli.add_argument(
        "--json", action="store_true", help="include all paths in a local JSON report"
    )
    cli.add_argument(
        "-n",
        "--limit",
        type=int,
        default=10,
        help="largest files to display (default 10)",
    )
    args = cli.parse_intermixed_args(argv)
    if args.limit < 0:
        cli.error("--limit cannot be negative")
    sources = [(p, "folder") for p in args.folders]
    if args.ollama:
        sources.append((ollama_models(), "ollama"))
    if args.hub or not sources:
        sources.append((Path(hub) if hub else hub_cache(), "hub"))
    report = scan(sources, args.verify)
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2))
    else:
        show(report, args.limit)
    return int(bool(report["issues"]))


if __name__ == "__main__":
    sys.exit(run())
