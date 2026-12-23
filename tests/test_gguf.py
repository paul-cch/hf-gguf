"""Offline behavior checks. Model files below are empty fixtures of known sizes."""

from __future__ import annotations

import io
import json
import shlex
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import hf_gguf as cli

GIB = 2**30
REV = "1" * 40
PARTS = [
    {"path": f"model-0000{i}-of-00002.gguf", "bytes": 3, "sha256": str(i) * 64}
    for i in (1, 2)
]
INDEX = {
    "sources": [
        {
            "name": "Example",
            "repo": "demo/Example-GGUF",
            "base_model": "demo/Example",
            "revision": REV,
            "variants": [
                {
                    "profile": 0,
                    "model_bytes": 4 * GIB,
                    "files": PARTS,
                    "quant": "Q4_K_M",
                    "context_limit": 8192,
                }
            ],
        }
    ],
    "profiles": [
        {
            "f16": {"2048": [GIB // 2, GIB // 2], "8192": [3 * GIB, GIB // 2]},
            "q8_0": {"8192": [GIB, GIB // 2]},
        }
    ],
    "snapshot": "2026-12-23",
    "llama_cpp": "example",
    "counts": {"repositories": 1},
}
VISION = {
    "catalog_sha256": cli.plans.INDEX_SHA,
    "snapshot": INDEX["snapshot"],
    "mtmd": "example",
    "files": [
        {
            "path": "image.gguf",
            "bytes": 5,
            "sha256": "e" * 64,
            "revision": "2" * 40,
            "repo": "demo/Projector",
            "text_repos": ["demo/Example-GGUF"],
            "choices": {"0": [1024, GIB, 128]},
        }
    ],
}


DRAFT = {
    "path": "mtp-Q4_0.gguf",
    "sha256": "d" * 64,
    "bytes": 7,
    "aliases": "",
    "status": "planned",
}
MTP = {
    "catalog_sha256": cli.plans.INDEX_SHA,
    "snapshot": INDEX["snapshot"],
    "llama_cpp": INDEX["llama_cpp"],
    "contexts": [2048, 8192],
    "caches": ["f16", "q8_0"],
    "limits": [0, 2],
    "sources": [
        {
            "repo": "demo/Example-GGUF",
            "revision": REV,
            "drafts": [DRAFT],
            "builds": [
                {
                    "files": PARTS,
                    "model": 4 * GIB - GIB // 4,
                    "cli_repack": GIB // 4,
                    "quant": "Q4_K_M",
                    "limit": 8192,
                    "route": "separate",
                    "plans": [{"path": DRAFT["path"], "weights": GIB, "profile": 0}],
                }
            ],
        }
    ],
    "profiles": [
        [[GIB, GIB // 2, 0, 0, 0], [GIB, GIB // 2, GIB // 4, GIB // 3, 2]] * 4
    ],
}


class Plans(unittest.TestCase):
    def invoke(self, *args):
        buf = io.StringIO()
        with (
            patch.object(
                cli.plans,
                "load_index",
                side_effect=lambda offline, vision=False, mtp=False: (
                    MTP if mtp else VISION if vision else INDEX
                ),
            ),
            redirect_stdout(buf),
            redirect_stderr(io.StringIO()),
        ):
            code = cli.main(args)
        return code, buf.getvalue()

    def test_separate_mtp_and_local_cache(self):
        args = ["demo/Example-GGUF:Q4_K_M", "--mtp", "-m", "16", "--command"]
        code, raw = self.invoke(*args[:-1], "--json")
        (row,) = json.loads(raw)
        self.assertEqual((code, row["model_bytes"]), (0, 5 * GIB - GIB // 4))
        code, raw = self.invoke(*args)
        self.assertEqual(code, 0)
        self.assertIn("llama-server -m", raw)
        self.assertIn("--spec-draft-n-max 2", raw)
        self.assertIn("--no-repack", raw)
        self.assertNotIn(" --repack", raw)
        self.assertIn(" -md ", raw)
        with tempfile.TemporaryDirectory(prefix="hf cache '") as folder:
            root = Path(folder)

            def lookup(repo, filename, revision):
                self.assertEqual((repo, revision), ("demo/Example-GGUF", REV))
                return str(root / filename)

            with patch.object(cli, "try_to_load_from_cache", side_effect=lookup):
                for part in PARTS:
                    (root / part["path"]).write_bytes(b"x" * part["bytes"])
                self.assertEqual(self.invoke(*args, "--cached"), (1, ""))
                (root / DRAFT["path"]).write_bytes(b"x" * DRAFT["bytes"])
                code, raw = self.invoke(*args, "--cached")
                self.assertEqual(code, 0)
                command = shlex.split(raw)
                self.assertEqual(command[0], "llama-server")
                self.assertEqual(
                    command[command.index("-md") + 1], str(root / DRAFT["path"])
                )
                self.assertIn("--offline", command)
                self.assertNotIn("download", command)

    def test_budget_and_context(self):
        args = ["demo/Example-GGUF:Q4_K_M", "-m", "9", "--json"]
        code, raw = self.invoke(*args)
        (row,) = json.loads(raw)
        self.assertEqual(
            (code, row["status"], row["longest_fit_tokens"], row["command"]),
            (1, "over", 2048, None),
        )
        code, raw = self.invoke(*args, "--kv", "q8_0")
        (row,) = json.loads(raw)
        self.assertEqual(
            (code, row["longest_fit_tokens"], row["spare_bytes"]), (0, 8192, GIB // 2)
        )
        self.assertIn(REV, row["command"])
        for f in PARTS:
            self.assertIn(f["path"], row["command"])
        self.assertIn("--no-mmproj", row["command"])

    def assert_planner_flags(self, command):
        self.assertIn("--repack", command)
        self.assertNotIn("--no-repack", command)
        for flag, value in (("-t", "2"), ("-tb", "2"), ("--fit", "off"), ("-ngl", "0")):
            self.assertEqual(command.count(flag), 1)
            self.assertEqual(command[command.index(flag) + 1], value)

    def test_planner_settings_in_printed_commands(self):
        for mode in ([], ["--vision"]):
            code, raw = self.invoke("demo/Example-GGUF", "--command", "-m", "16", *mode)
            self.assertEqual(code, 0)
            self.assert_planner_flags(shlex.split(raw))

    def test_missing_part_in_cache_and_space_in_path(self):
        with tempfile.TemporaryDirectory(prefix="hf cache '") as folder:
            root = Path(folder)

            def lookup(repo, filename, revision):
                self.assertEqual(
                    revision, REV if repo == "demo/Example-GGUF" else "2" * 40
                )
                return str(root / filename)

            args = ["Example", "--cached", "--vision", "--command", "-m", "16"]
            with patch.object(cli, "try_to_load_from_cache", side_effect=lookup):
                (root / PARTS[0]["path"]).write_bytes(b"aaa")
                self.assertEqual(self.invoke(*args), (1, ""))
                (root / PARTS[1]["path"]).write_bytes(b"bbb")
                (root / "image.gguf").write_bytes(b"bad")
                self.assertEqual(self.invoke(*args), (1, ""))
                (root / "image.gguf").write_bytes(b"image")
                code, raw = self.invoke(*args)
                self.assertEqual(code, 0)
                command = shlex.split(raw)
                self.assertEqual(command[0], "llama-cli")
                self.assertIn("--offline", command)
                self.assert_planner_flags(command)
                self.assertEqual(
                    command[command.index("--mmproj") + 1], str(root / "image.gguf")
                )

    def test_projector_changes_fit(self):
        args = ["https://huggingface.co/demo/Example-GGUF", "-m", "11", "--json"]
        self.assertEqual(self.invoke(*args)[0], 0)
        code, raw = self.invoke(*args, "--vision")
        (row,) = json.loads(raw)
        self.assertEqual(
            (code, row["spare_bytes"], row["vision_delta_bytes"]), (1, -GIB // 2, GIB)
        )

    def test_container_limit_and_quarter_gib_rounding(self):
        with (
            patch.object(cli.psutil, "virtual_memory") as vm,
            patch.object(
                Path,
                "read_text",
                side_effect=[str(6 * GIB + GIB // 3), FileNotFoundError()],
            ),
        ):
            vm.return_value.total = 64 * GIB
            self.assertEqual(cli.ram(), 6.25)

    def test_bad_arguments(self):
        for args in (
            ["-m", "nan"],
            ["-m", "16", "--reserve", "16"],
            ["--ctx", "7K"],
            ["demo/link?token=redacted"],
            ["demo:x", "-q", "y"],
        ):
            with self.assertRaises(SystemExit) as ex, redirect_stderr(io.StringIO()):
                cli.arguments(
                    [*args, "--memory", "12"]
                    if args[0] not in ("-m", "--memory")
                    else args
                )
            self.assertEqual(ex.exception.code, 2)
