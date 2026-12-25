# From paul-cch/which-gguf at f863af3f3b501ebfee2ea9eb47bee77a3ebd5325 (MIT). See tools/sync_tables.py.
"""Look up a Qwen4 or DeepSeek 1214 table and print verified download options."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path

FLAGS = "--offline --fit-print on --fit off --no-repack -ngl 0 -fa on -c 32768 -ctk f16 -ctv f16 -b 512 -ub 128 -t 2 -tb 2"
BASE = "https://paul-cch.github.io/which-gguf/reuse/"
BLOCK = 4 * 1024**2


def load():
    root = Path(__file__).resolve().parent
    cat = (root / "catalog.js").read_bytes()
    proof = (root / "gguf-table-proof.json").read_bytes()
    if (
        hashlib.sha256(cat).hexdigest() != "0612263aa72f55b57281822c227991c88662ea056922be44c3a5da08b7ac66a3"
        or hashlib.sha256(proof).hexdigest() != "1f56b8aa050d460475394c2aa721bdbbb752a7f19b8b1bcbc10071febe966786"
    ):
        raise ValueError("Check the installed GGUF table index.")
    if not cat.startswith(b"window.tableCatalog=") or not cat.endswith(b";\n"):
        raise ValueError("Check the table index.")
    data = json.loads(cat.split(b"=", 1)[1][:-2])
    if data["schema"] != 1 or data["engine"] != "b13638":
        raise ValueError("Unsupported index version.")
    headers = {
        file: base64.b64decode(raw, validate=True)
        for file, raw in json.loads(proof)["header_base64"].items()
    }
    for file, record in data["records"].items():
        header = headers[file]
        if (
            len(header) != record["header_bytes"]
            or hashlib.sha256(header).hexdigest() != record["header_sha256"]
            or not 0 <= record["padding_bytes"] <= 4096
            or len(header) + record["payload_bytes"] + record["padding_bytes"]
            != record["size"]
        ):
            raise ValueError("Inconsistent header or file size.")
    return data, headers


def signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def identify(path, records, headers, prove=False):
    """Read the file once. Optional alternate digests use only the table payload."""
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Select one regular GGUF file.")
    with path.open("rb") as stream:
        if signature(os.fstat(stream.fileno())) != signature(info):
            raise ValueError("The file changed before the check.")
        result = check_stream(stream, info.st_size, records, headers, prove)
        if signature(os.fstat(stream.fileno())) != signature(info):
            raise ValueError("The file changed during the check.")
    if signature(path.stat()) != signature(info):
        raise ValueError("The path changed during the check.")
    return result


def check_stream(stream, length, records, headers, prove=False):
    """Check a binary stream of known length without seeking or storing weights."""
    candidates = [h for h, row in records.items() if row["size"] == length]
    if not candidates:
        raise ValueError(
            "No table in the index has this length. Check the file and release."
        )
    widths = {len(headers[h]) for h in candidates}
    if len(widths) != 1:
        raise ValueError("Ambiguous header sizes.")
    start = stream.read(widths.pop())
    possible = [h for h in candidates if start.startswith(headers[h])]
    if not possible:
        raise ValueError(
            "Unrecognized table header. Check the release and the shard number."
        )
    sizes = {(len(headers[h]), records[h]["payload_bytes"]) for h in possible}
    if len(sizes) != 1:
        raise ValueError("Ambiguous table boundaries.")
    width, size = sizes.pop()
    groups = {records[h]["group"] for h in possible}
    check = {
        h: hashlib.sha256(headers[h])
        for h, r in records.items()
        if prove and r["group"] in groups and r["payload_bytes"] == size
    }
    original = hashlib.sha256(start[:width])
    done = 0
    while done < size:
        block = stream.read(min(BLOCK, size - done))
        if not block:
            raise ValueError("Short read. Check the file.")
        original.update(block)
        for digest in check.values():
            digest.update(block)
        done += len(block)
        if done % (4 * 1024**3) == 0 and sys.stderr.isatty():
            print(f"Checked {done / 1e9:.1f} of {size / 1e9:.1f} GB", file=sys.stderr)
    remaining = length - size - width
    end = stream.read(remaining + 1)
    if len(end) != remaining:
        raise ValueError("The file length changed during the check.")
    original.update(end)
    actual = original.hexdigest()
    if actual not in possible:
        raise ValueError(
            "The SHA-256 does not match a known file. Do not substitute it."
        )
    proved = []
    if prove:
        for other, record in records.items():
            if record["group"] != records[actual]["group"]:
                continue
            if other not in check:
                raise ValueError("Unexpected tensor size.")
            digest = check[other]
            digest.update(bytes(record["padding_bytes"]))
            if digest.hexdigest() != other:
                raise ValueError("An alternate header did not reproduce its file hash.")
            proved.append(other)
    return actual, sorted(proved)


def field(name):
    if not isinstance(name, str) or not all(
        re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", s) for s in name.split("/")
    ):
        raise ValueError("Unsafe path in the index.")
    return name


def command(table_path, digest, target, files, dry_run):
    """Generate shell text only. Quote local paths even when they look simple."""
    repo = field(target["repo"])
    rev = target["revision"]
    if (
        repo.count("/") != 1
        or not re.fullmatch("[a-f0-9]{40}", rev)
        or not re.fullmatch("[a-f0-9]{64}", digest)
        or not files
    ):
        raise ValueError("Unpinned input.")
    if not table_path.startswith(("/", "./")) or any(
        c in table_path for c in ",\r\n\0"
    ):
        raise ValueError("Use a local path without commas or line breaks.")
    dest = "./gguf-" + rev[:8]
    names = [field(f["path"]) for f in files]
    download = [
        f"hf download {repo} \\",
        *[f"  {path} \\" for path in names],
        f"  --revision {rev} --local-dir {dest}",
    ]
    if dry_run:
        return "\n".join(download) + " --dry-run"
    quoted = "'" + table_path.replace("'", "'\"'\"'") + "'"
    lines = [
        "(",
        "  set -eu",
        "  table=" + quoted,
        '  case "$table" in *,*) echo "Use a path without commas" >&2; exit 1 ;; esac',
        '  [ -f "$table" ] || { echo "Table not found" >&2; exit 1; }',
        "  if command -v sha256sum >/dev/null 2>&1; then",
        '    actual=$(sha256sum < "$table")',
        "  else",
        '    actual=$(shasum -a 256 < "$table")',
        "  fi",
        '  [ "${actual%% *}" = "'
        + digest
        + '" ] || { echo "Wrong table" >&2; exit 1; }',
        *["  " + line for line in download],
        f'  llama-fit-params -m {dest}/{names[0]} --ple "$table" \\',
        "    " + FLAGS,
        ")",
    ]
    return "\n".join(lines)


def transfers(data, src):
    lookup = {f["id"]: f for f in data["files"]}
    first = data["records"][src["sha256"]]
    result = []
    for build in data["builds"]:
        target = lookup[build["table"]]
        expected = data["records"][target["sha256"]]
        if (
            not build["mib"]
            or build["id"] == src["id"]
            or first["group"] != expected["group"]
        ):
            continue
        required = sum(f["bytes"] for f in build["files"])
        result.append(
            {
                "target": build["id"],
                "repo": target["repo"],
                "revision": target["revision"],
                "skip": target["path"],
                "table_sha256": target["sha256"],
                "identical_file": src["sha256"] == target["sha256"],
                "download_bytes": required,
                "saved_bytes": expected["size"],
                "fresh_bytes": required + expected["size"],
                "files": build["files"],
            }
        )
    return sorted(result, key=lambda x: (x["download_bytes"], x["target"]))


def select(items, key):
    found = [i for i in items if i["id"].lower() == key.lower()]
    if len(found) != 1:
        raise ValueError("Unknown ID. Use --list to see the choices.")
    return found[0]


def run(args, data, headers):
    files = data["files"]
    if args.list:
        if args.to is not None or args.prove or args.dry_run:
            raise ValueError("Use --list on its own or with --json.")
        return {
            "sources": [f["id"] for f in files],
            "targets": sorted({r["target"] for f in files for r in transfers(data, f)}),
        }
    if args.prove and not args.file:
        raise ValueError("--prove requires --file.")
    if args.dry_run and not args.to:
        raise ValueError("--dry-run requires a destination with --to.")
    proved = []
    aliases = []
    if args.source is not None:
        src = select(files, args.source)
    else:
        if args.file:
            value, proved = identify(args.file, data["records"], headers, args.prove)
        else:
            value = args.sha256.lower()
            if not re.fullmatch("[0-9a-f]{64}", value):
                raise ValueError("Use all 64 hexadecimal digits.")
        matches = [f for f in files if f["sha256"] == value]
        if not matches:
            raise ValueError("No table has that SHA-256 in this snapshot.")
        aliases = [f["id"] for f in matches]
        name = args.file.name if args.file else None
        src = min(
            matches,
            key=lambda f: (
                f["id"].lower() == (args.to or "").lower(),
                Path(f["path"]).name != name,
                f["id"],
            ),
        )
    choices = transfers(data, src)
    entry = data["records"][src["sha256"]]
    result = {
        "source": src["id"],
        "path": src["path"],
        "sha256": src["sha256"],
        "format": entry["format"],
        "local_file_checked": bool(args.file),
        "exact_file_aliases": aliases,
        "reproduced_sha256": proved,
    }
    if args.to is not None:
        build = select(data["builds"], args.to)
        item = next((r for r in choices if r["target"] == build["id"]), None)
        if not item:
            if src["id"] == build["id"]:
                raise ValueError("Select a different target build.")
            if not build["mib"]:
                raise ValueError(
                    "This target failed the CPU planner. No command is available."
                )
            raise ValueError(
                "The tables differ. Keep the table that comes with the target."
            )
        local = str(args.file.absolute()) if args.file else "./" + field(src["path"])
        result.update(
            match=item,
            dry_run=args.dry_run,
            command=command(local, src["sha256"], item, item["files"], args.dry_run),
        )
    else:
        result.update(matches=choices)
    return result
