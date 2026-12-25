"""Verify or refresh the bundled GGUF lookup code and data from a local checkout."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

SOURCE = "f863af3f3b501ebfee2ea9eb47bee77a3ebd5325"
DIGESTS = {
    "tools/table_reuse/gguf_reuse.py": "f958ac64541ae347b40080aa50ae24955d1a017d34b9bcb0884efb6dbcb66769",
    "docs/reuse/catalog.js": "0612263aa72f55b57281822c227991c88662ea056922be44c3a5da08b7ac66a3",
    "data/gguf-table-proof.json": "1f56b8aa050d460475394c2aa721bdbbb752a7f19b8b1bcbc10071febe966786",
}
HERE = Path(__file__).resolve().parents[1] / "hf_gguf_tables"


def read(repo, name):
    raw = subprocess.check_output(["git", "-C", repo, "show", SOURCE + ":" + name])
    if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Check the pinned input for {name}")
    return raw


def adapt(original):
    """Reuse the library functions. Only data loading and the CLI entry point differ."""
    code = original.decode()
    code = code[: code.index("\ndef display(")].rstrip()
    code = code.replace("import argparse\n", "").replace("import zipfile\n", "")
    start = code.index("    if hasattr(__loader__")
    end = code.index("    if not cat.startswith(", start)
    loader = """    root = Path(__file__).resolve().parent
    cat = (root / "catalog.js").read_bytes()
    proof = (root / "gguf-table-proof.json").read_bytes()
    if (
        hashlib.sha256(cat).hexdigest() != "{catalog}"
        or hashlib.sha256(proof).hexdigest() != "{proof}"
    ):
        raise ValueError("Check the installed GGUF table index.")
""".format(
        catalog=DIGESTS["docs/reuse/catalog.js"],
        proof=DIGESTS["data/gguf-table-proof.json"],
    )
    header = (
        f"# From paul-cch/which-gguf at {SOURCE} (MIT). See tools/sync_tables.py.\n"
    )
    return (header + code[:start] + loader + code[end:] + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--write", action="store_true", help="replace bundled files")
    args = parser.parse_args()
    files = {
        "engine.py": adapt(read(args.checkout, "tools/table_reuse/gguf_reuse.py")),
        "catalog.js": read(args.checkout, "docs/reuse/catalog.js"),
        "gguf-table-proof.json": read(args.checkout, "data/gguf-table-proof.json"),
    }
    for name, raw in files.items():
        dest = HERE / name
        if args.write:
            dest.write_bytes(raw)
        if dest.read_bytes() != raw:
            raise ValueError(f"Local copy differs for {name}")
        print(hashlib.sha256(raw).hexdigest(), name)


if __name__ == "__main__":
    main()
