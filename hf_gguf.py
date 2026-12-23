"""Find GGUF files that fit your CPU memory before downloading the weights."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
from pathlib import Path
from urllib.error import URLError

import psutil
import which_gguf as plans
from huggingface_hub import try_to_load_from_cache

GIB = 2**30


def ram():
    """Physical memory in GiB, capped by the visible cgroup and rounded down."""
    size = psutil.virtual_memory().total
    for limit in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        try:
            n = int(Path(limit).read_text().strip())
        except (OSError, ValueError):
            continue
        if n > 0:
            size = min(size, n)
    return min(2048, (size // (GIB // 4)) / 4)


def arguments(argv):
    parser = argparse.ArgumentParser(
        prog="hf gguf",
        description=__doc__,
        allow_abbrev=False,
        epilog="Examples: hf gguf Qwen3.5-4B -m 16   |   hf gguf unsloth/Qwen3.5-4B-GGUF:Q4_K_M -c 128K",
    )
    parser.add_argument(
        "model",
        nargs="?",
        default="",
        help="name, base model, owner/repo or owner/repo:QUANT",
    )
    parser.add_argument(
        "-m",
        "--memory",
        "--ram",
        type=float,
        help="total RAM in GiB (default: detect locally)",
    )
    parser.add_argument(
        "--reserve", type=float, help="GiB for the OS and other apps (default: up to 3)"
    )
    parser.add_argument(
        "-c",
        "--context",
        "--ctx",
        type=plans.context,
        default=8192,
        help="2K, 4K, 8K (default), 16K, 32K, 64K, 128K or 256K",
    )
    parser.add_argument(
        "-q", "--quant", help="exact quantization label, such as Q4_K_M"
    )
    parser.add_argument(
        "--min-bits",
        type=int,
        default=4,
        choices=range(1, 17),
        metavar="N",
        help="minimum nominal bits, default 4. An exact label takes priority.",
    )
    parser.add_argument(
        "--kv",
        choices=("f16", "q8_0", "q4_0"),
        default="f16",
        help="key and value cache format",
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        help="include an image encoder and copyable example",
    )
    parser.add_argument(
        "--image-max-tokens",
        type=int,
        default=0,
        choices=(256, 512, 1024, 2048),
        help="request a measured image cap and enable vision",
    )
    parser.add_argument("--projector", help="vision file path or full SHA-256")
    parser.add_argument(
        "--cached",
        action="store_true",
        help="require every part at the indexed revision in the local Hub cache",
    )
    parser.add_argument(
        "--offline", action="store_true", help="use only previously cached indexes"
    )
    parser.add_argument(
        "--all", action="store_true", help="include multiple quantizations per model"
    )
    parser.add_argument(
        "-n", "--limit", type=int, default=6, help="maximum results (default 6)"
    )
    out = parser.add_mutually_exclusive_group()
    out.add_argument(
        "--json",
        action="store_true",
        help="emit an array of plans, file hashes, commands and web links",
    )
    out.add_argument(
        "--command",
        action="store_true",
        help="print only the first fitting POSIX shell command, without running it",
    )
    plans.mtp_options(parser)
    parser.add_argument("--version", action="version", version="hf gguf 1.1.0")
    args = parser.parse_args(argv)
    args.detected = args.memory is None
    if args.detected:
        args.memory = ram()
    if not 1 <= args.memory <= 2048:
        parser.error("choose between 1 and 2048 GiB with --memory")
    if args.reserve is None:
        args.reserve = min(3, math.floor(args.memory * 2) / 4)
    if not 0 <= args.reserve < args.memory or not all(
        (4 * n).is_integer() for n in (float(args.reserve), float(args.memory))
    ):
        parser.error("use 0.25 GiB steps and reserve less than total RAM")
    if args.limit < 1:
        parser.error("--limit must be positive")
    args.model = args.model.strip()
    if args.model.startswith("https://huggingface.co/"):
        args.model = args.model.removeprefix("https://huggingface.co/").rstrip("/")
    if ":" in args.model:
        args.model, _, label = args.model.partition(":")
        if not label or not args.model or args.quant or ":" in label:
            parser.error("specify one quantization with :LABEL or --quant")
        args.quant = label
    if args.model.count("/") > 1 or "?" in args.model or "#" in args.model:
        parser.error(
            f"use the repository name or check a specific file at {plans.APP}inspect.html"
        )
    args.device = "cpu"
    args.vision = bool(args.vision or args.projector or args.image_max_tokens)
    plans.mtp_settings(parser, args)
    args.pinned = True
    args.offline |= os.getenv("HF_HUB_OFFLINE", "").upper() in {
        "1",
        "YES",
        "ON",
        "TRUE",
    }
    return args


def cached_file(source, part):
    path = try_to_load_from_cache(
        source["repo"], part["path"], revision=source["revision"]
    )
    if (
        isinstance(path, str)
        and Path(path).is_file()
        and Path(path).stat().st_size == part["bytes"]
    ):
        return path
    return None


def local_command(row):
    """Match all parts by snapshot and size without opening model contents."""
    parts = [cached_file(row, part) for part in row["files"]]
    if not all(parts):
        return None
    if row.get("mtp"):
        draft = row["draft"]
        extra = cached_file(draft, draft) if draft else None
        if draft and not extra:
            return None
        opts = plans.mtp_args(row, parts[0], extra) + ["--offline"]
        if any(any(ord(c) < 32 or ord(c) == 127 for c in arg) for arg in opts):
            raise ValueError("A local path contains control characters.")
        return shlex.join(opts)
    cmd = ["llama-cli", "-m", parts[0], "--offline"]
    if "projector" in row:
        p = row["projector"]
        image = cached_file(p, p)
        if not image:
            return None
        cmd += [
            "--mmproj",
            image,
            "--no-mmproj-offload",
            "--image",
            "./photo.jpg",
            "-p",
            "Describe this image.",
            "-n",
            "128",
            "--single-turn",
        ]
        if row["image_max_override"]:
            cmd += ["--image-max-tokens", str(row["image_max_override"])]
    else:
        cmd.append("--no-mmproj")
    cmd += [
        "--repack",
        "-t",
        "2",
        "-tb",
        "2",
        "--fit",
        "off",
        "-ngl",
        "0",
        "-fa",
        "on",
        "-c",
        str(row["ctx"]),
        "-b",
        str(row.get("batch", 512)),
        "-ub",
        str(row.get("microbatch", 128)),
        "-ctk",
        row["kv"],
        "-ctv",
        row["kv"],
    ]
    if any(any(ord(c) < 32 or ord(c) == 127 for c in arg) for arg in cmd):
        raise ValueError("A local path contains control characters.")
    return shlex.join(cmd)


def find(index, args):
    # For an exact GGUF repository, also show what is over budget and how
    # much context could fit. Free text and base model names search for fits.
    args.check = any(
        args.model.casefold() == s["repo"].casefold() for s in index["sources"]
    )
    search = (
        plans.mtp_candidates
        if args.mtp
        else plans.vision_candidates
        if args.vision
        else plans.candidates
    )
    options = {}
    for row, rank in search(index, args):
        if args.cached:
            command = local_command(row)
            if not command:
                continue
            row["command"] = None if row["status"] == "over" else command
        elif row["command"] and not args.mtp:
            # Force the CPU settings used by the memory planner.
            # The vision command already fixes both thread counts and --fit.
            option = "--repack"
            if not args.vision:
                option += " -t 2 -tb 2 --fit off --no-mmproj"
            row["command"] = row["command"].replace(
                "llama-cli -m", f"llama-cli {option} -m", 1
            )
        key = plans.variant_key(row) if args.all else row["model"]
        score = (max(0, -row["spare_bytes"]), rank)
        if key not in options or score < options[key][0]:
            options[key] = (score, row)
    rows = [r for _, r in options.values()]
    if args.all:
        rows.sort(key=lambda r: r["total_bytes"])
    return rows[: args.limit]


def show(rows, args, index):
    fits = bool(rows and rows[0]["command"])
    if args.json:
        print(json.dumps(rows, indent=2))
    elif args.command:
        if fits:
            print(rows[0]["command"])
        else:
            print("No matching plan fits. Omit --command for details.", file=sys.stderr)
    else:
        kind = "detected" if args.detected else "specified"
        print(
            f"CPU / {args.memory:g} GiB {kind}, {args.reserve:g} reserved / {args.context // 1024}K context / {args.kv} KV"
        )
        print(f"Which GGUF? / {index['snapshot']} / planned buffers in GiB")
        if not rows:
            if args.mtp and not args.cached:
                print(
                    f"No matching CPU MTP plan. Check the build, draft and context at {plans.APP}mtp/index.html"
                )
            elif args.cached:
                print(
                    "No matching cached plan. Only complete snapshots at the indexed revisions and sizes count."
                )
            else:
                print(
                    "No matching plan. Try fewer tokens, a smaller file or another model."
                )
            print(
                f"Outside the {index['counts']['repositories']}-repository snapshot? Check a public file at {plans.APP}inspect.html"
            )
            return 1
        print(f"\n{'Disk':>6} {'RAM':>6} {'Spare':>7}  {'Quant':<14}  Repository")
        for r in rows:
            print(
                f"{r['file_bytes'] / GIB:6.2f} {r['total_bytes'] / GIB:6.2f} {r['spare_bytes'] / GIB:7.2f}  {r['quant']:<14}  {r['repo']}"
            )
            if args.mtp:
                print("                        " + plans.describe_mtp(r))
            if args.vision:
                print(
                    f"                         + {r['projector']['path']} ({r['vision_delta_bytes'] / 2**20:.1f} MiB extra)"
                )
        best = rows[0]
        limit = best["longest_fit_tokens"]
        window = f"{limit // 1024}K" if limit else "none"
        status = {"fits": "Fits", "tight": "Tight fit", "over": "Over budget"}
        print(
            f"\n{status[best['status']]} · Largest tested context that fits: {window}"
        )
        print(
            "  ".join(
                f"{kv} {size / GIB:.2f} GiB"
                for kv, size in best["total_bytes_by_cache"].items()
            )
        )
        if args.vision and best["image_may_fill_context"]:
            print("A large image may fill this context. Try a smaller image cap.")
        if not fits:
            alternatives = [
                f"--kv {kv}"
                for kv, size in best["total_bytes_by_cache"].items()
                if size <= best["available_bytes"]
            ]
            if limit:
                alternatives.append(f"--context {window}")
            if alternatives:
                print("Try " + " or ".join(alternatives) + " with the same weights.")
            else:
                print("Try a smaller model or a smaller weight file.")
        if fits:
            if args.cached:
                print(
                    "\nLocal files matched by revision and size. Contents have not been hashed."
                )
            else:
                print(
                    "\nReview the model terms before downloading. Run in an empty directory."
                )
            if args.vision:
                print("Replace ./photo.jpg with your own image.")
            print(best["command"])
        print("\nCompare settings:", best["url"])
    return 0 if fits else 1


def main(argv=None):
    args = arguments(argv)
    try:
        index = plans.load_index(args.offline)
        return show(find(index, args), args, index)
    except (OSError, URLError, ValueError) as err:
        print(f"hf gguf: {err}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
