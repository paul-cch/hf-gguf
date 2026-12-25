"""Find Qwen4 or DeepSeek 1214 tables you can reuse. Works entirely offline."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import stat
from argparse import Namespace
from pathlib import Path
from urllib.parse import urlencode

from hf_gguf_scan import PLACEHOLDER, READ_FLAGS, signature

from . import engine as gg


def arguments(argv):
    p = argparse.ArgumentParser(
        prog="hf gguf switch",
        allow_abbrev=False,
        description=__doc__,
        epilog="IDs look like deepseek/unsloth/UD-IQ2_XXS. Use --list for this snapshot. "
        "Only --file hashes a whole local file. No command is executed.",
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--cached",
        action="store_true",
        help="find Hub cache candidates by blob name, length and header",
    )
    group.add_argument("--file", type=Path, help="check the SHA-256 of one table file")
    group.add_argument("--sha256", help="look up a whole-file SHA-256")
    group.add_argument("--from", dest="source", help="existing ID or OWNER/REPO:QUANT")
    group.add_argument("--list", action="store_true", help="show supported IDs")
    p.add_argument("--to", help="destination ID or OWNER/REPO:QUANT")
    p.add_argument(
        "--prove",
        action="store_true",
        help="reproduce all matching headers in one --file pass",
    )
    p.add_argument(
        "--keep-free",
        type=float,
        metavar="GiB",
        help="require this much free space after a download in the current folder",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="print a size preview command (default with --to)",
    )
    mode.add_argument(
        "--fetch-command",
        action="store_true",
        help="print a checksum-guarded download and memory check",
    )
    p.add_argument(
        "--json", action="store_true", help="show paths, checksums and byte counts"
    )
    p.add_argument(
        "--offline",
        action="store_true",
        help="accepted for compatibility, always offline",
    )
    a = p.parse_args(argv)
    if a.prove and not a.file:
        p.error("--prove requires --file")
    if (a.dry_run or a.fetch_command) and not a.to:
        p.error("specify a target with --to")
    if a.list and (a.to is not None or a.keep_free is not None):
        p.error("use --list on its own or with --json")
    if a.keep_free is not None:
        if not math.isfinite(a.keep_free) or not 0 <= a.keep_free <= 2**32:
            p.error("--keep-free requires a nonnegative amount in GiB")
        if not a.to:
            p.error("--keep-free requires --to")
    a.dry_run = bool(a.to and not a.fetch_command)
    return a


def resolve(data, spec, *, target):
    """Match only complete, unambiguous owner/repo:label or catalog IDs."""
    files = {f["id"]: f for f in data["files"]}
    choices = data["builds"] if target else data["files"]
    if ":" not in spec:
        return gg.select(choices, spec)["id"]
    hits = []
    for row in choices:
        src = files[row["table"]] if target else row
        key = src["repo"] + ":" + row["id"].split("/")[-1]
        if key.casefold() == spec.casefold():
            hits.append(row["id"])
    if len(hits) != 1:
        raise ValueError("Unknown or ambiguous build. Use --list for valid IDs.")
    return hits[0]


def directory(path):
    try:
        s = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISDIR(s.st_mode) and not getattr(s, "st_file_attributes", 0) & (
        PLACEHOLDER | getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def header_matches(path, record, header):
    """Check only the header. Commands independently verify the full local digest."""
    meta = path.lstat()
    if (
        not stat.S_ISREG(meta.st_mode)
        or meta.st_size != record["size"]
        or getattr(meta, "st_file_attributes", 0) & PLACEHOLDER
        or (
            meta.st_size > 4096
            and hasattr(meta, "st_blocks")
            and meta.st_blocks * 512 < meta.st_size
        )
    ):
        return False
    with os.fdopen(os.open(path, READ_FLAGS), "rb", buffering=0) as f:
        return (
            signature(meta) == signature(os.fstat(f.fileno()))
            and f.read(len(header)) == header
            and signature(meta) == signature(os.fstat(f.fileno()))
        )


def blob_target(root, path):
    """Accept regular blobs or the Hub's version 1 shared Xet store layout."""
    if not path.is_symlink():
        return path
    link = path.readlink()
    name = link.name
    if not re.fullmatch("[0-9a-f]{64}", name):
        return None
    store = root / "blobs"
    target = store / name[:2] / name
    if link not in (target, Path(os.path.relpath(target, path.parent))):
        return None
    if not directory(store) or not directory(target.parent):
        return None
    marker = store / ".huggingface-shared-blobs"
    if not header_matches(marker, {"size": 2}, b"1\n"):
        return None
    return target


def candidates(hub, data, headers):
    """Find one real local path per known digest, including older Hub snapshots."""
    root = Path(hub).expanduser().resolve()
    found = {}
    if not directory(root):
        if root.exists():
            raise ValueError("The Hub cache path is not a directory.")
        return found
    for repo in sorted(root.iterdir()):
        if not repo.name.startswith("models--") or not directory(repo):
            continue
        blobs = repo / "blobs"
        if not directory(blobs):
            continue
        for path in blobs.iterdir():
            key = path.name
            if key not in headers or key in found:
                continue
            try:
                target = blob_target(root, path)
                if target and header_matches(
                    target, data["records"][key], headers[key]
                ):
                    found[key] = target
            except FileNotFoundError:
                # Broken link or another process removed a cache entry.
                continue
    return found


def cached(args, data, headers, hub):
    found = candidates(hub, data, headers)
    options = []
    lookup = {f["id"]: f["sha256"] for f in data["files"]}
    group = None
    if args.to:
        target = gg.select(data["builds"], args.to)
        group = data["records"][lookup[target["table"]]]["group"]
    for key, path in sorted(found.items()):
        if args.to and (
            data["records"][key]["group"] != group
            or not any(k == key and name != args.to for name, k in lookup.items())
        ):
            continue
        selector = Namespace(**vars(args))
        selector.sha256 = key
        row = gg.run(selector, data, headers)
        row["cache_path"] = str(path)
        row["cache_check"] = "blob_name_size_header"
        options.append(row)
    if not args.to or not options:
        return {"candidates": options}
    options.sort(key=lambda r: (not r["match"]["identical_file"], r["sha256"]))
    best = options[0]
    best["compatible_cache_files"] = len(options)
    if not args.dry_run:
        match = best["match"]
        path = best["cache_path"]
        if not path.isprintable():
            raise ValueError("Use a cache path without control characters.")
        best["command"] = gg.command(path, best["sha256"], match, match["files"], False)
    return best


def plan(args, data, headers, hub):
    if args.source is not None:
        args.source = resolve(data, args.source, target=False)
    if args.to is not None:
        args.to = resolve(data, args.to, target=True)
        if not gg.select(data["builds"], args.to)["mib"]:
            raise ValueError(
                "This destination failed the CPU plan. No command available."
            )
    if args.file:
        local = args.file.expanduser()
        if args.to and not str(local.absolute()).isprintable():
            raise ValueError("Use a file path without control characters.")
        info = local.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Select one regular GGUF file.")
        if getattr(info, "st_file_attributes", 0) & PLACEHOLDER:
            raise ValueError("Download the cloud file before checking it.")
        if not any(r["size"] == info.st_size for r in data["records"].values()):
            raise ValueError("No table in this snapshot has that file size.")
        if (
            info.st_size > 4096
            and hasattr(info, "st_blocks")
            and info.st_blocks * 512 < info.st_size
        ):
            raise ValueError("The file looks sparse. Check the download first.")
        args.file = local
    if args.cached:
        out = cached(args, data, headers, hub)
    else:
        out = gg.run(args, data, headers)
    if "match" not in out:
        return out
    out["url"] = (
        gg.BASE + "#" + urlencode({"from": out["source"], "to": args.to}, safe="/")
    )
    if args.keep_free is not None:
        free = shutil.disk_usage(Path.cwd()).free
        reserve = math.ceil(args.keep_free * 2**30)
        extra = free - out["match"]["download_bytes"] - reserve
        out["disk"] = dict(free_bytes=free, reserve_bytes=reserve, spare_bytes=extra)
        if extra < 0:
            out["command"] = None
    return out


def describe(row):
    print(row["source"], row["format"], row["sha256"])
    if row.get("cache_path"):
        print("  Cache candidate. Only the name, size and header match.")
        print("  Path", ascii(row["cache_path"]))
    elif row["local_file_checked"]:
        print("  Local file verified by SHA-256.")
    else:
        print("  Index lookup only. Check the file before use.")
    if row["reproduced_sha256"]:
        print("  Reproduced whole-file hashes", len(row["reproduced_sha256"]))


def show(out):
    if "sources" in out:
        for name in ("sources", "targets"):
            print(name.capitalize())
            print("\n".join(sorted(out[name])))
    elif "candidates" in out:
        for row in out["candidates"]:
            describe(row)
            print("  Matching destinations", len(row["matches"]))
        if out["candidates"]:
            print("Use --to with an ID or verify a path with --file.")
        else:
            print("No matching Hub blob. Try --file for a separate download.")
    elif "matches" in out:
        describe(out)
        print("\nNew GB  Skip GB  Destination ID")
        for r in out["matches"]:
            print(
                f"{r['download_bytes'] / 1e9:6.2f}  {r['saved_bytes'] / 1e9:7.2f}  {r['target']}"
            )
        if not out["matches"]:
            print("No other verified destination for this table.")
    else:
        describe(out)
        item = out["match"]
        print("Skip", item["skip"], f"({item['saved_bytes'] / 1e9:.2f} GB)")
        print(
            "Remaining download",
            f"{item['download_bytes'] / 1e9:.2f} GB",
            "in",
            len(item["files"]),
            "files",
        )
        print("Compare", out["url"])
        if "disk" in out:
            extra = out["disk"]["spare_bytes"]
            print(f"Space above reserve in this folder: {extra / 2**30:+.2f} GiB")
            if extra < 0:
                print("Insufficient disk space. No command printed.")
                return
        if out["dry_run"]:
            print("\nPreview only. Use --fetch-command to print the download steps.")
        else:
            print(
                "\nReview before running in a fresh directory. Confirm the table path."
            )
        print(out["command"])


def run(argv, *, hub):
    args = arguments(argv)
    out = plan(args, *gg.load(), hub)
    if args.json:
        print(json.dumps(out, ensure_ascii=True, sort_keys=True))
    else:
        show(out)
    return int(
        out.get("candidates") == []
        or out.get("matches") == []
        or out.get("command", "") is None
    )
