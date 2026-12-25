"""Test the shipped table catalog and use tiny files to exercise the local reader."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import hf_gguf as cli
import hf_gguf_tables as switch
from hf_gguf_tables import engine

SRC = "deepseek/unsloth/UD-IQ2_XXS"
DEST = "deepseek/unsloth/UD-Q2_K_XL"
INDEX, HEADERS = engine.load()


def fixture():
    """Two recognized toy headers, one tensor. Retain the real destination paths."""
    headers = [b"GGUF-1", b"GGUF-two"]
    data = [h + b"12345678" for h in headers]
    keys = [hashlib.sha256(b).hexdigest() for b in data]
    samples = [engine.select(INDEX["files"], key) for key in (SRC, DEST)]
    files = [{**s, "sha256": key} for s, key in zip(samples, keys, strict=True)]
    records = {
        key: dict(
            size=len(b), group=keys[0], format="Q5_K", payload_bytes=8, padding_bytes=0
        )
        for key, b in zip(keys, data, strict=True)
    }
    builds = [engine.select(INDEX["builds"], key) for key in (SRC, DEST)]
    return (
        dict(records=records, files=files, builds=builds),
        dict(zip(keys, headers, strict=True)),
        data,
    )


class TestSwitch(unittest.TestCase):
    def invoke(self, *args, status=0):
        with (
            patch.object(
                cli.plans, "load_index", side_effect=AssertionError("network")
            ),
            patch("socket.getaddrinfo", side_effect=AssertionError("network")),
            redirect_stderr(io.StringIO()) as err,
            redirect_stdout(io.StringIO()) as out,
        ):
            code = cli.main(["switch", *args, "--offline", "--json"])
        self.assertEqual(code, status, err.getvalue())
        if code == 2:
            self.assertEqual(out.getvalue(), "")
            self.assertTrue(err.getvalue())
            return err.getvalue()
        self.assertEqual(err.getvalue(), "")
        return json.loads(out.getvalue())

    def test_all_pairs_have_pinned_files_and_expected_counts(self):
        names = self.invoke("--list")
        self.assertEqual((len(names["sources"]), len(names["targets"])), (87, 85))
        total = different = 0
        for f in INDEX["files"]:
            src = f["id"]
            self.assertEqual(
                switch.resolve(
                    INDEX, f["repo"] + ":" + src.split("/")[-1], target=False
                ),
                src,
            )
            for match in engine.transfers(INDEX, f):
                self.assertEqual(
                    switch.resolve(
                        INDEX,
                        match["repo"] + ":" + match["target"].split("/")[-1],
                        target=True,
                    ),
                    match["target"],
                )
                self.assertNotIn(
                    match["table_sha256"], {r["sha256"] for r in match["files"]}
                )
                self.assertEqual(
                    sum(r["bytes"] for r in match["files"]),
                    match["fresh_bytes"] - match["saved_bytes"],
                )
                different += int(not match["identical_file"])
                total += 1
        self.assertEqual((total, different), (1054, 651))

    def test_preview_requires_no_network_or_disk_write(self):
        row = self.invoke(
            "--from", "unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ2_XXS", "--to", DEST
        )
        self.assertTrue(row["dry_run"])
        self.assertEqual(row["match"]["download_bytes"], 199621533565)
        self.assertEqual(row["match"]["saved_bytes"], 135172021792)
        self.assertTrue(row["command"].endswith("--dry-run"))
        self.assertNotIn(row["match"]["skip"], row["command"])
        self.assertFalse(row["local_file_checked"])
        self.assertEqual(row["url"], engine.BASE + "#from=" + SRC + "&to=" + DEST)
        lookup = self.invoke(
            "--sha256", row["sha256"].upper(), "--to", DEST, "--fetch-command"
        )
        self.assertEqual(row["match"], lookup["match"])
        self.assertIn("llama-fit-params -m", lookup["command"])
        self.assertIn('--ple "$table"', lookup["command"])

    def test_keep_free_is_inclusive_and_counts_bytes_not_rounded_gb(self):
        free = 199621533565 + 20 * 2**30
        for extra in (-1, 0, 1):
            with patch.object(
                shutil, "disk_usage", return_value=SimpleNamespace(free=free + extra)
            ):
                plan = self.invoke(
                    "--from",
                    SRC,
                    "--to",
                    DEST,
                    "--fetch-command",
                    "--keep-free",
                    "20",
                    status=int(extra < 0),
                )
            self.assertEqual(plan["disk"]["spare_bytes"], extra)
            self.assertEqual(plan["command"] is None, extra < 0)

    def test_wrong_table_format_or_target_never_yields_a_command(self):
        for a, b in (
            ("qwen4/unsloth/UD-IQ2_XXS", "qwen4/AtomicChat/AD-Q4-Quality"),
            (SRC, "deepseek/unsloth/Q8_0"),
            (SRC, "deepseek/magnitudedev/IQ2_XXS"),
            (SRC, SRC),
            (SRC, "qwen4/unsloth/UD-IQ2_XXS"),
            (SRC, "not-a-model"),
        ):
            self.invoke("--from", a, "--to", b, "--fetch-command", status=2)

    def test_known_local_file_reproduces_both_checksums(self):
        d, headers, rows = fixture()
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(engine, "load", return_value=(d, headers)),
        ):
            path = Path(td) / "test's table $(touch anything).gguf"
            path.write_bytes(rows[0])
            result = self.invoke(
                "--file", str(path), "--prove", "--to", DEST, "--fetch-command"
            )
            self.assertTrue(result["local_file_checked"])
            self.assertEqual(result["reproduced_sha256"], sorted(headers))
            self.assertEqual(
                shlex.split(result["command"].splitlines()[2]), ["table=" + str(path)]
            )
            self.assertEqual(path.read_bytes(), rows[0])
            path.write_bytes(rows[0][:-1] + b"0")
            self.invoke("--file", str(path), "--to", DEST, status=2)

    def test_cache_ignores_outside_links_and_duplicates(self):
        d, headers, rows = fixture()
        key = next(iter(headers))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "hub"
            blob = root / "models--org--name/blobs" / key
            blob.parent.mkdir(parents=True)
            external = Path(td) / "outside"
            external.write_bytes(rows[0])
            blob.symlink_to(external)
            (root / "models--linked").symlink_to(
                root / "models--org--name", target_is_directory=True
            )
            self.assertEqual(switch.candidates(root, d, headers), {})
            blob.unlink()
            blob.write_bytes(rows[0][:-1])
            self.assertEqual(switch.candidates(root, d, headers), {})
            blob.write_bytes(b"X" + rows[0][1:])
            self.assertEqual(switch.candidates(root, d, headers), {})
            blob.write_bytes(rows[0])
            other = root / "models--org--second/blobs" / key
            other.parent.mkdir(parents=True)
            other.write_bytes(rows[0])
            self.assertEqual(switch.candidates(root, d, headers), {key: blob})

    def test_only_managed_links_into_shared_store_are_accepted(self):
        data, headers, rows = fixture()
        key = next(iter(headers))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve() / "hub"
            blob = root / "models--org--a/blobs" / key
            blob.parent.mkdir(parents=True)
            store = root / "blobs"
            target = store / "01" / ("01" * 32)
            target.parent.mkdir(parents=True)
            target.write_bytes(rows[0])
            blob.symlink_to(os.path.relpath(target, blob.parent))
            marker = store / ".huggingface-shared-blobs"

            def found():
                return switch.candidates(root, data, headers)

            self.assertEqual(found(), {})
            marker.write_bytes(b"2\n")
            self.assertEqual(found(), {})
            marker.write_bytes(b"1\n")
            self.assertEqual(found(), {key: target})
            blob.unlink()
            blob.symlink_to(target)
            self.assertEqual(found(), {key: target})
            other = Path(td) / "away"
            target.rename(other)
            self.assertEqual(found(), {})
            target.symlink_to(other)
            self.assertEqual(found(), {})
            target.unlink()
            other.rename(target)
            target.parent.rename(Path(td) / "prefix")
            target.parent.symlink_to(Path(td) / "prefix", target_is_directory=True)
            self.assertEqual(found(), {})

    def test_unknown_size_is_rejected_without_opening_a_file(self):
        with tempfile.TemporaryDirectory() as td:
            local = Path(td) / "not-the-table.gguf"
            local.write_bytes(b"GGUF")
            with patch.object(engine, "identify", side_effect=AssertionError("opened")):
                self.invoke("--file", str(local), status=2)
                self.invoke("--file", td, status=2)

    @unittest.skipUnless(
        os.name == "posix" and shutil.which("sha256sum"),
        "needs a POSIX shell and sha256sum",
    )
    def test_a_cache_header_hit_is_not_a_verified_file(self):
        d, headers, rows = fixture()
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(engine, "load", return_value=(d, headers)),
            patch.object(cli, "HF_HUB_CACHE", td),
        ):
            blob = Path(td) / "models--org--a'b/blobs" / next(iter(headers))
            blob.parent.mkdir(parents=True)
            self.assertEqual(self.invoke("--cached", status=1)["candidates"], [])
            blob.write_bytes(rows[0][:-1] + b"0")
            row = self.invoke("--cached", "--to", DEST, "--fetch-command")
            self.assertFalse(row["local_file_checked"])
            self.assertEqual(row["cache_path"], str(blob))
            self.assertEqual(row["cache_check"], "blob_name_size_header")
            for name in ("hf", "llama-fit-params"):
                tool = Path(td) / name
                tool.write_text("#!/bin/sh\nprintf '%s\\n' " + name + " >> calls\n")
                tool.chmod(0o700)
            (Path(td) / "sha256sum").symlink_to(shutil.which("sha256sum"))

            def execute():
                return subprocess.run(
                    ["/bin/sh", "-c", row["command"]],
                    env={"PATH": td},
                    capture_output=True,
                    timeout=5,
                    cwd=td,
                )

            self.assertNotEqual(execute().returncode, 0)
            self.assertFalse((Path(td) / "calls").exists())
            blob.write_bytes(rows[0])
            r = execute()
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(
                (Path(td) / "calls").read_text().splitlines(),
                ["hf", "llama-fit-params"],
            )

    def test_input_flags_fail_before_opening_a_file(self):
        for params in (
            ["--cached", "--prove"],
            ["--from", SRC, "--fetch-command"],
            ["--list", "--to", DEST],
            ["--file", "missing", "--to", SRC, "--keep-free", "nan"],
        ):
            with self.assertRaises(SystemExit) as e, redirect_stderr(io.StringIO()):
                switch.arguments(params)
            self.assertEqual(e.exception.code, 2)

    def test_damaged_bundled_data_is_rejected(self):
        with patch.object(
            Path, "read_bytes", return_value=b"window.tableCatalog={};\n"
        ):
            with self.assertRaisesRegex(ValueError, "installed GGUF table index"):
                engine.load()


if __name__ == "__main__":
    unittest.main()
