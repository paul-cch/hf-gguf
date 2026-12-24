"""Compare two indexed GGUF layouts without downloading models."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import which_gguf as plans

REVISION = "4e40bd0ed898876da4b56fd31cea73fa6bf30625"
INDEX_URL = f"https://raw.githubusercontent.com/paul-cch/which-gguf/{REVISION}/docs/gguf-diff/layouts.bin"
DIGEST = "8d7bd768cff9be9f0cbee0d46cc9726dd02c0a3d38214420d3c7ad0b6d95f567"
LENGTH = 1858113
GROUPS = ("experts", "shared", "attention", "token", "head", "lookup", "other")
METRICS = (
    "type",
    "ne0",
    "ne1",
    "ne2",
    "ne3",
    "elements",
    "tensor_bytes",
    "part",
    "file_offset",
)
FIELDS = ("tensor_name", "comparison", "category", "change_bytes") + tuple(
    f"{side}_{field}" for side in ("a", "b") for field in METRICS
)


def decode(raw):
    # Check before decompressing. Only this fixed, reviewed snapshot is supported.
    if len(raw) != LENGTH or hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("GGUF Diff index failed its SHA-256 or length check.")
    data = json.loads(gzip.decompress(raw))
    if data["schema"] != 1:
        raise ValueError("Unsupported GGUF Diff index.")
    return data


def load_index(offline=False):
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "which-gguf"
    )
    target = cache / f"{DIGEST}.bin"
    if target.is_file():
        with target.open("rb") as f:
            return decode(f.read(LENGTH + 1))
    if offline or os.environ.get("HF_HUB_OFFLINE", "").upper() in {
        "1",
        "ON",
        "TRUE",
        "YES",
    }:
        raise ValueError("Missing GGUF Diff index. Run hf gguf diff once online.")
    with urlopen(INDEX_URL, timeout=25) as response:
        raw = response.read(LENGTH + 1)
    data = decode(raw)
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as f:
        path = Path(f.name)
        try:
            f.write(raw)
            f.close()
            path.replace(target)
        finally:
            path.unlink(missing_ok=True)
    return data


def resolve(index, spec):
    link = plans.hub_link(spec)
    if link:
        name, quant = plans.link_build(
            link,
            (
                (b[1], b[2], b[3], (part[1] for part in b[5]))
                for b in index["builds"]
                if b[1].casefold() == link[0].casefold()
            ),
        )
        spec = name + ":" + quant
    repo, sep, label = spec.partition(":")
    if not sep or not repo or not label or ":" in label:
        raise ValueError(
            "Use OWNER/REPO:QUANT for A and QUANT or OWNER/REPO:QUANT for B."
        )
    choices = {
        b[3].casefold(): b
        for b in index["builds"]
        if b[1].casefold() == repo.casefold()
    }
    if not choices:
        raise ValueError(
            "Unknown repository in this snapshot. Use an exact indexed OWNER/REPO."
        )
    if label.casefold() not in choices:
        labels = sorted(b[3] for b in choices.values())
        raise ValueError("Unknown quantization. Choose " + ", ".join(labels))
    return choices[label.casefold()]


def category(name):
    if re.fullmatch(r"blk\.\d+\.ffn_(gate_up|gate|up|down)_exps\.weight", name):
        return "experts"
    if re.fullmatch(r"blk\.\d+\.ffn_(gate_up|gate|up|down)_shexp\.weight", name):
        return "shared"
    if re.match(r"blk\.\d+\.attn_", name):
        return "attention"
    return {
        "token_embd.weight": "token",
        "output.weight": "head",
        "per_layer_token_embd.weight": "lookup",
    }.get(name, "other")


def layout(index, build):
    model, repo, revision, quant, arch, parts = build
    files, tensors = [], {}
    payload = 0
    for part, (sha, path) in enumerate(parts, 1):
        start, alignment, length, ids = index["parts"][sha]
        files.append({"path": path, "sha256": sha, "bytes": length})
        end = start
        for code in ids:
            shape_id, type_id = divmod(code, 256)
            name, *shape = index["shapes"][shape_id]
            kind, block, stride = index["types"][type_id]
            if name in tensors or len(shape) != 4 or shape[0] % block:
                raise ValueError("Duplicate tensor name or inconsistent dimensions.")
            values = math.prod(shape)
            size = values // block * stride
            offset = (end + alignment - 1) // alignment * alignment
            tensors[name] = (kind, *shape, values, size, part, offset)
            end = offset + size
            payload += size
        if not 0 <= length - end < alignment:
            raise ValueError("Tensor offsets disagree with the shard size.")
    total = sum(f["bytes"] for f in files)
    info = {
        "key": f"{repo}:{quant}",
        "model": model,
        "architecture": arch,
        "revision": revision,
        "files": files,
        "file_bytes": total,
        "overhead_bytes": total - payload,
    }
    return info, tensors


def difference(a, b, group=None):
    info_a, left = a
    info_b, right = b
    counts = dict.fromkeys(["same", "changed", "shape", "added", "removed"], 0)
    matched = changed = 0
    rows = []
    formats_a, formats_b = Counter(), Counter()
    empty = (None,) * len(METRICS)
    for name in dict.fromkeys((*left, *right)):
        role = category(name)
        if group and group != role:
            continue
        x, y = left.get(name), right.get(name)
        if x is None:
            status = "added"
        elif y is None:
            status = "removed"
        elif x[1:5] != y[1:5]:
            status = "shape"
        else:
            matched += x[5]
            status = "same" if x[0] == y[0] else "changed"
            if status == "changed":
                changed += x[5]
        if x:
            formats_a[x[0]] += 1
        if y:
            formats_b[y[0]] += 1
        delta = (y[6] if y else 0) - (x[6] if x else 0)
        counts[status] += 1
        fields = (name, status, role, delta, *(x or empty), *(y or empty))
        rows.append(dict(zip(FIELDS, fields, strict=True)))
    rows.sort(key=lambda r: (-abs(r["change_bytes"]), r["tensor_name"]))
    tensor_delta = sum(r["change_bytes"] for r in rows)
    overhead = info_b["overhead_bytes"] - info_a["overhead_bytes"]
    change = info_b["file_bytes"] - info_a["file_bytes"]
    if not group and tensor_delta + overhead != change:
        raise ValueError("Tensor changes do not reconcile with file sizes.")
    present = {f["sha256"] for f in info_a["files"]}
    shared = [f for f in info_b["files"] if f["sha256"] in present]
    same_bytes = sum(f["bytes"] for f in shared)
    query = {"a": info_a["key"], "b": info_b["key"]}
    if group:
        query["group"] = group
    return {
        "a": info_a,
        "b": info_b,
        "file_change_bytes": change,
        "overhead_change_bytes": overhead,
        "shared_files": len(shared),
        "shared_bytes": same_bytes,
        "b_only_bytes": info_b["file_bytes"] - same_bytes,
        "group": group,
        "counts": counts,
        "formats_a": dict(formats_a),
        "formats_b": dict(formats_b),
        "matched_elements": matched,
        "changed_elements": changed,
        "tensor_change_bytes": tensor_delta,
        "link": "https://paul-cch.github.io/which-gguf/gguf-diff/#" + urlencode(query),
        "rows": rows,
    }


def size(n, signed=False):
    prefix = "-" if n < 0 else "+" if signed and n else ""
    for unit, name in [(10**9, "GB"), (10**6, "MB"), (1000, "kB")]:
        if abs(n) >= unit:
            return f"{prefix}{abs(n) / unit:,.2f} {name}"
    return f"{prefix}{abs(n):,} B"


def show(result, limit):
    for side in ("a", "b"):
        info = result[side]
        print(f"{side.upper()}  {info['key']}  {size(info['file_bytes'])}")
    print(f"File size change: {size(result['file_change_bytes'], True)} (B minus A)")
    shared = result["shared_files"]
    print(f"Identical files: {shared} ({size(result['shared_bytes'])}) by SHA-256")
    print(
        f"Files unique to B: {size(result['b_only_bytes'])} before cache or chunk reuse"
    )
    print()
    print("Selected tensors: " + (result["group"] or "all"))
    for side in ("a", "b"):
        kinds = Counter(result["formats_" + side])
        text = ", ".join(f"{count} {kind}" for kind, count in kinds.most_common())
        print(f"{side.upper()}  {text or 'none'}")
    counts = result["counts"]
    print(
        f"{counts['changed']:,} changed type, {counts['same']:,} same type and shape, "
        f"{counts['shape']:,} changed shape, {counts['added']:,} added, {counts['removed']:,} removed"
    )
    matched, changed = result["matched_elements"], result["changed_elements"]
    if matched:
        print(
            f"{changed:,} of {matched:,} values ({changed / matched:.1%}) changed storage type "
            "among matching names and shapes"
        )
    print(f"Tensor bytes: {size(result['tensor_change_bytes'], True)}")
    if result["group"] is None:
        print(f"Headers and padding: {size(result['overhead_change_bytes'], True)}")
    changes = [r for r in result["rows"] if r["comparison"] != "same"]
    if changes:
        print(f"\nLargest changes ({min(len(changes), limit)} of {len(changes)})")
    for row in changes[:limit]:
        suffix = " (shape)" if row["comparison"] == "shape" else ""
        print(
            f"  {size(row['change_bytes'], True):>12}  {row['a_type'] or '-'} -> "
            f"{row['b_type'] or '-'}  {row['tensor_name']}{suffix}"
        )
    print("\nEqual layouts do not establish equal weights, speed or quality.")
    print(result["link"])


def run(argv):
    parser = argparse.ArgumentParser(
        prog="hf gguf diff",
        description=__doc__,
        allow_abbrev=False,
        epilog="Example: hf gguf diff unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL UD-Q5_K_XL --group lookup",
    )
    parser.add_argument(
        "a", metavar="OWNER/REPO:QUANT", help="reference build or public GGUF file URL"
    )
    parser.add_argument(
        "b",
        metavar="QUANT",
        help="label in A's repo, OWNER/REPO:QUANT or a GGUF file link",
    )
    parser.add_argument(
        "--group", choices=GROUPS, help="limit tensor statistics and rows to this group"
    )
    parser.add_argument(
        "--offline", action="store_true", help="require the cached 1.86 MB tensor index"
    )
    parser.add_argument(
        "-n",
        "--limit",
        type=int,
        default=5,
        help="largest changes in text output (default 5)",
    )
    out = parser.add_mutually_exclusive_group()
    out.add_argument(
        "--json",
        action="store_true",
        help="print summaries, file hashes and all selected tensors",
    )
    out.add_argument(
        "--csv",
        action="store_true",
        help="print all selected rows in GGUF Diff CSV format",
    )
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("choose a positive limit")
    index = load_index(args.offline)
    a = resolve(index, args.a)
    b = resolve(index, args.b if ":" in args.b else a[1] + ":" + args.b)
    result = difference(layout(index, a), layout(index, b), args.group)
    result["snapshot"] = index["snapshot"]
    if args.json:
        print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    elif args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(result["rows"])
    else:
        show(result, args.limit)
    return 0
