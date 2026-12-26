"""Check GGUF memory on CPU or Apple silicon before downloading weights."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import sys
from pathlib import Path
from urllib.error import URLError

import psutil
import which_gguf as plans
from huggingface_hub import try_to_load_from_cache
from huggingface_hub.constants import HF_HUB_CACHE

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
        epilog="Try hf gguf Qwen3.5-4B -m 16 or hf gguf unsloth/Qwen3.5-4B-GGUF:Q4_K_M -c 128K. "
        "Use hf gguf moe --help to split a model across a discrete GPU and system RAM. "
        "Use hf gguf context --help to find the longest context for a file. "
        "Run hf gguf fit --file model.gguf --pick to find GPU layers with llama-fit-params. "
        "Use hf gguf diff --help to compare tensor formats and shared files. "
        "Use hf gguf switch --help to reuse a Qwen4 or DeepSeek lookup table. "
        "Use hf gguf scan --help to check local copies across model folders.",
    )
    parser.add_argument(
        "model",
        nargs="?",
        default="",
        help="name, owner/repo[:QUANT] or a public Hub model or GGUF URL",
    )
    parser.add_argument(
        "-m",
        "--memory",
        "--ram",
        type=float,
        help="total RAM in GiB (default: detect locally)",
    )
    parser.add_argument(
        "--reserve", type=float, help="GiB for the OS and other apps (default: up to 3 on CPU, 4 on Mac)"
    )
    parser.add_argument(
        "--device", choices=("cpu", "mac"), default="cpu",
        help="use CPU plans (default) or Apple M3 Metal plans for text",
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
        "--disk",
        action="store_true",
        help="count missing files and check free space on the Hub cache volume",
    )
    parser.add_argument(
        "--keep-free",
        type=float,
        metavar="GIB",
        help="leave this much disk space after downloading (enables --disk, default 2 GiB)",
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
    parser.add_argument("--version", action="version", version="hf gguf 1.11.0")
    args = parser.parse_args(argv)
    if args.keep_free is not None:
        if not math.isfinite(args.keep_free * GIB) or args.keep_free < 0:
            parser.error(
                "--keep-free must be a nonnegative amount of disk space in GiB"
            )
        args.disk = True
    else:
        args.keep_free = 2.0
    args.detected = args.memory is None
    if args.detected:
        args.memory = ram()
    if not 1 <= args.memory <= 2048:
        parser.error("choose between 1 and 2048 GiB with --memory")
    if args.reserve is None:
        args.reserve = min(4 if args.device == "mac" else 3, math.floor(args.memory * 2) / 4)
    if not 0 <= args.reserve < args.memory or not all(
        (4 * n).is_integer() for n in (float(args.reserve), float(args.memory))
    ):
        parser.error("use 0.25 GiB steps and reserve less than total RAM")
    if args.limit < 1:
        parser.error("--limit must be positive")
    args.model = args.model.strip()
    try:
        args.link = plans.hub_link(args.model)
    except ValueError as exc:
        parser.error(str(exc))
    if args.link:
        args.model = args.link[0]
    elif ":" in args.model:
        args.model, _, label = args.model.partition(":")
        if not label or not args.model or args.quant or ":" in label:
            parser.error("specify one quantization with :LABEL or --quant")
        args.quant = label
    if args.model.count("/") > 1 or "?" in args.model or "#" in args.model:
        parser.error(
            f"use the repository name or check a specific file at {plans.APP}inspect.html"
        )
    args.vision = bool(args.vision or args.projector or args.image_max_tokens)
    if args.device == "mac" and args.vision:
        parser.error("Vision plans cover CPU memory only. Use --device cpu with --vision.")
    plans.mtp_settings(parser, args)
    args.pinned = True
    args.offline |= os.getenv("HF_HUB_OFFLINE", "").upper() in {
        "1",
        "YES",
        "ON",
        "TRUE",
    }
    return args


def cache_entry(source, part):
    """Distinguish a missing part from a snapshot that needs manual inspection."""
    path = try_to_load_from_cache(
        source["repo"], part["path"], revision=source["revision"]
    )
    if not isinstance(path, str):
        return "missing", None
    if not Path(path).is_file() or Path(path).stat().st_size != part["bytes"]:
        return "conflict", None
    return "cached", path


def cache_free():
    """Measure the cache filesystem without creating directories."""
    root = Path(HF_HUB_CACHE).expanduser().absolute()
    try:
        while not root.exists() and not root.is_symlink() and root.parent != root:
            root = root.parent
        if root.is_dir():
            return shutil.disk_usage(root).free
    except OSError:
        pass
    return None


def local_args(row, model, extra):
    if row.get("mtp"):
        return plans.mtp_args(row, model, extra) + ["--offline"]
    cmd = ["llama-cli", "-m", model, "--offline"]
    if "projector" in row:
        cmd += [
            "--mmproj",
            extra,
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
        "all" if row.get("device") == "mac" else "0",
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
    if row.get("device") == "mac":
        cmd += ["-dev", "MTL0"]
    return cmd


def cache_plan(row, args, free, seen):
    """Account for each pinned part and use that same cache in the printed command."""
    parts = [(row, part) for part in row["files"]]
    extra = row.get("draft") or row.get("projector")
    if extra:
        parts.append((extra, extra))
    states, paths = [], []
    for source, part in parts:
        key = source["repo"], source["revision"], part["path"], part["bytes"]
        if key not in seen:
            seen[key] = cache_entry(source, part)
        state, path = seen[key]
        states.append(state)
        paths.append(path)
    cached = states.count("cached")
    if args.cached and cached != len(parts):
        return False
    missing = sum(
        part["bytes"]
        for (_, part), state in zip(parts, states, strict=True)
        if state != "cached"
    )
    if args.disk:
        keep = math.ceil(args.keep_free * GIB)
        spare = None if free is None else free - keep - missing
        if "conflict" in states:
            status = "conflict"
        elif not missing:
            status = "cached"
        elif spare is None:
            status = "unknown"
        else:
            status = "fits" if spare >= 0 else "over"
        row["disk"] = {
            "status": status,
            "free_bytes": free,
            "keep_free_bytes": keep,
            "missing_bytes": missing,
            "cached_bytes": row["file_bytes"] - missing,
            "spare_bytes": spare,
            "parts": len(parts),
            "cached_parts": cached,
            "conflicting_parts": states.count("conflict"),
        }
        if status not in ("cached", "fits"):
            row["command"] = None
            return args.check
    if row["status"] == "over":
        row["command"] = None
    elif args.cached:
        cmd = local_args(row, paths[0], paths[-1] if extra else None)
        if any(any(ord(c) < 32 or ord(c) == 127 for c in arg) for arg in cmd):
            raise ValueError("A local path contains control characters.")
        row["command"] = shlex.join(cmd)
    else:
        row["command"] = cache_command(row, parts, states, extra)
    return True


def cache_command(row, parts, states, extra):
    """Use the CLI to resolve snapshot paths, without publishing private paths."""
    steps = []
    for i, ((source, part), state) in enumerate(zip(parts, states, strict=True)):
        variable = (
            "MODEL" if i == 0 else "EXTRA" if extra and i == len(parts) - 1 else None
        )
        if not variable and state == "cached":
            continue
        cmd = shlex.join(
            [
                "hf",
                "download",
                source["repo"],
                part["path"],
                "--revision",
                source["revision"],
                "--quiet",
            ]
        )
        if state == "cached":
            cmd = "HF_HUB_OFFLINE=1 " + cmd
        if variable:
            steps.append(f'{variable}="$({cmd})"')
        else:
            steps.append(cmd + " >/dev/null")
    opts = local_args(row, "MODEL", "EXTRA" if extra else None)
    steps.append(
        " ".join(
            '"$' + arg + '"' if arg in ("MODEL", "EXTRA") else shlex.quote(arg)
            for arg in opts
        )
    )
    return " &&\n".join(steps)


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
    seen = {}
    free = cache_free() if args.disk else None
    for row, rank in search(index, args):
        if args.cached or args.disk:
            if not cache_plan(row, args, free, seen):
                continue
        elif row["command"] and not args.mtp:
            # Match the requested planner. Mac commands already supply -t 2 and MTL0.
            option = "--repack"
            if args.device == "mac":
                option += " -tb 2 --fit off --no-mmproj"
            elif not args.vision:
                option += " -t 2 -tb 2 --fit off --no-mmproj"
            row["command"] = row["command"].replace(
                "llama-cli -m", f"llama-cli {option} -m", 1
            )
        key = plans.variant_key(row) if args.all else row["model"]
        score = (row["command"] is None, max(0, -row["spare_bytes"]), rank)
        if key not in options or score < options[key][0]:
            options[key] = (score, row)
    rows = [r for _, r in options.values()]
    if args.all:
        rows.sort(key=lambda r: (r["command"] is None, r["total_bytes"]))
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
        pool = "Apple M3 Metal" if args.device == "mac" else "CPU"
        print(
            f"{pool} / {args.memory:g} GiB {kind}, {args.reserve:g} reserved / {args.context // 1024}K context / {args.kv} KV"
        )
        print(f"Which GGUF? / {index['snapshot']} / planned buffers in GiB")
        if args.disk:
            print(
                f"Hub cache / keep {args.keep_free:g} GiB free on disk. Each row is a separate choice."
            )
        if not rows:
            if args.disk and not args.cached:
                print(
                    "No matching plan fits both budgets. Use owner/repo:QUANT for a breakdown."
                )
            elif args.mtp and not args.cached:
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
        if args.disk:
            free = rows[0]["disk"]["free_bytes"]
            if free is None:
                print("Could not measure free space. Only complete cache hits can run.")
            else:
                print(
                    f"Free now: {free / GIB:.2f} GiB. New counts files missing at the pinned revision."
                )
        new = f"{'New':>7} " if args.disk else ""
        print(f"\n{'Disk':>6} {new}{'RAM':>6} {'Spare':>7}  {'Quant':<14}  Repository")
        for r in rows:
            new = f"{r['disk']['missing_bytes'] / GIB:7.2f} " if args.disk else ""
            print(
                f"{r['file_bytes'] / GIB:6.2f} {new}{r['total_bytes'] / GIB:6.2f} {r['spare_bytes'] / GIB:7.2f}  {r['quant']:<14}  {r['repo']}"
            )
            if args.device == "mac":
                print(
                    f"        b{r['llama_build']} · Metal {r['metal_bytes'] // 2**20} MiB + "
                    f"host {r['host_bytes'] // 2**20} MiB + 2 MiB for rounding"
                )
            if args.disk:
                disk = r["disk"]
                label = f"{disk['cached_parts']}/{disk['parts']} cached"
                if disk["status"] == "conflict":
                    label += (
                        " · file size mismatch, inspect the cache before downloading"
                    )
                elif disk["status"] == "over":
                    label += (
                        f" · disk short by {abs(disk['spare_bytes']) / GIB:.3f} GiB"
                    )
                elif disk["status"] == "unknown":
                    label += " · disk space unknown"
                elif disk["status"] == "cached":
                    label += " · no model download"
                else:
                    label += f" · {disk['spare_bytes'] / GIB:.2f} GiB disk spare after reserve"
                print("        " + label)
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
            f"\nRAM: {status[best['status']]} · Largest tested context that fits: {window}"
        )
        print(
            "  ".join(
                f"{kv} {size / GIB:.2f} GiB"
                for kv, size in best["total_bytes_by_cache"].items()
            )
        )
        if args.vision and best["image_may_fill_context"]:
            print("A large image may fill this context. Try a smaller image cap.")
        if best["status"] == "over":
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
            if args.cached or (args.disk and best["disk"]["status"] == "cached"):
                print(
                    "\nLocal files matched by revision and size. Contents have not been hashed."
                )
            elif args.disk:
                print(
                    "\nReview the model terms. This command uses the Hub cache. Temporary files can use extra space."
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
    if argv is None:
        argv = sys.argv[1:]
    try:
        if argv and argv[0] == "fit":
            from which_gguf_device import main as fit

            return fit(argv[1:], prog="hf gguf fit")
        if argv and argv[0] == "moe":
            from which_gguf_moe import main as moe

            return moe(argv[1:], prog="hf gguf moe")
        if argv and argv[0] == "context":
            from which_gguf_context import main as context

            return context(argv[1:], prog="hf gguf context", detect=ram)
        if argv and argv[0] == "switch":
            from hf_gguf_tables import run

            return run(argv[1:], hub=HF_HUB_CACHE)
        if argv and argv[0] == "scan":
            from hf_gguf_scan import run

            return run(argv[1:], hub=HF_HUB_CACHE)
        if argv and argv[0] == "diff":
            from hf_gguf_diff import run

            return run(argv[1:])
        args = arguments(argv)
        index = plans.load_index(args.offline)
        plans.select_link(index, args, args.link)
        return show(find(index, args), args, index)
    except (OSError, URLError, ValueError) as err:
        print(f"hf gguf: {err}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
