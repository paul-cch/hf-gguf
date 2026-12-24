"""Small cache layouts with no downloads or model inference."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import hf_gguf
import hf_gguf_scan as disk

MODEL = b"GGUF" + b"\0" * 123 + b"A"
SHA = hashlib.sha256(MODEL).hexdigest()


def put(p, data=MODEL):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def link(p, target):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.symlink_to(os.path.relpath(target, p.parent))
    return p


def snapshot(folder):
    return {
        f: (f.lstat().st_size, f.lstat().st_mtime_ns, f.lstat().st_ctime_ns)
        for f in folder.rglob("*")
    }


class ScanTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.hub = self.root / "hub"
        self.local = self.root / "LM Studio"
        self.ollama = self.root / "ollama"
        self.src = [(self.local, "folder")]
        for d in (self.local, self.ollama, self.hub):
            d.mkdir()

    def invoke(self, *args, status=0):
        out, err = io.StringIO(), io.StringIO()
        with (
            redirect_stdout(out),
            redirect_stderr(err),
            patch.object(hf_gguf, "HF_HUB_CACHE", str(self.hub)),
            patch.dict(os.environ, {"OLLAMA_MODELS": str(self.ollama)}),
            patch.object(hf_gguf.plans, "load_index", side_effect=AssertionError),
            patch("socket.socket.connect", side_effect=AssertionError),
        ):
            code = hf_gguf.main(["scan", *map(str, args)])
        self.assertEqual(code, status, err.getvalue())
        if "--json" in args:
            return json.loads(out.getvalue())
        return out.getvalue(), err.getvalue()

    def test_xet_snapshots_two_repos_hardlink_and_overlapping_folders(self):
        shared = put(self.hub / "blobs" / "dd" / ("d" * 64))
        for owner in ("one", "two"):
            repo = self.hub / ("models--" + owner + "--model")
            blob = link(repo / "blobs" / SHA, shared)
            for rev in ("a", "b"):
                link(repo / "snapshots" / (rev * 40) / "tiny.gguf", blob)
        os.link(shared, self.local / "renamed.GGUF")
        put(self.hub / "datasets--data" / "snapshots" / "test" / "ignored.gguf")
        put(self.hub / "models--one--model" / "other.gguf")
        before = snapshot(self.root)
        obj = self.invoke("--hub", self.local, self.local, "--verify", "--json")
        self.assertEqual(snapshot(self.root), before)
        self.assertEqual(
            (obj["paths"], len(obj["files"]), obj["logical_bytes"]), (5, 1, len(MODEL))
        )
        self.assertEqual(obj["files"][0]["hard_links"], 2)
        self.assertEqual(obj["same_size_files"], 0)
        self.assertEqual(obj["hashed_files"], 0)
        self.assertEqual(obj["extra_logical_bytes"], 0)
        self.assertEqual(obj["issues"], [])

    def test_hub_ollama_folder_and_different_bytes_at_the_same_size(self):
        put(self.hub / "models--one--repo" / "snapshots" / ("a" * 40) / "tiny.gguf")
        put(self.local / "first.gguf")
        put(self.local / "different.gguf", MODEL[:-1] + b"B")
        put(self.local / "unrelated.gguf", MODEL + b"xxx")
        put(self.ollama / "blobs" / ("sha256-" + SHA))
        put(self.ollama / "blobs" / ("sha256-" + "d" * 64), b"config")
        put(self.ollama / "blobs" / ("sha256-" + SHA + "-partial"))
        for folder, tag in (("manifests", "1b"), ("manifests-v2", "latest")):
            put(
                self.ollama / folder / "registry.ollama.ai/library/tiny" / tag,
                json.dumps(
                    {
                        "layers": [
                            {"digest": "sha256:" + SHA},
                            {"digest": "../../ignore"},
                        ]
                    }
                ).encode(),
            )
        before = snapshot(self.root)
        fields = ("--ollama", "--hub", self.local, "--json")
        with patch.object(disk.hashlib, "sha256", side_effect=AssertionError):
            preview = self.invoke(*fields)
        self.assertEqual(preview["same_size_files"], 4)
        self.assertEqual(preview["same_size_bytes"], 4 * len(MODEL))
        self.assertIsNone(preview["extra_logical_bytes"])
        self.assertEqual(preview["duplicate_groups"], [])
        result = self.invoke(*fields, "--verify")
        self.assertEqual((result["paths"], result["hashed_files"]), (5, 4))
        (group,) = result["duplicate_groups"]
        self.assertEqual((group["sha256"], len(group["files"])), (SHA, 3))
        self.assertEqual(result["extra_logical_bytes"], len(MODEL) * 2)
        self.assertEqual(
            [x["ollama_tags"] for x in result["files"] if x["ollama_tags"]],
            [["tiny:1b", "tiny:latest"]],
        )
        self.assertTrue(
            all(result["files"][i]["sha256"] == SHA for i in group["files"])
        )
        self.assertEqual(snapshot(self.root), before)

    def test_hub_only_is_the_default_and_ollama_alone_is_scoped(self):
        put(self.hub / "models--one--repo" / "snapshots" / "r" / "tiny.gguf")
        put(self.ollama / "blobs" / ("sha256-" + SHA))
        put(self.local / "tiny.gguf")
        for options, root in (
            ((), self.hub),
            (("--ollama",), self.ollama),
            ((self.local,), self.local),
        ):
            with self.subTest(root=root):
                obj = self.invoke(*options, "--json")
                self.assertEqual(obj["roots"], [str(root)])
                self.assertEqual(obj["paths"], 1)

    def test_separate_paths_with_the_same_size_are_not_duplicates(self):
        put(self.local / "a.gguf")
        put(self.local / "b.gguf", MODEL[:-1] + b"B")
        with patch.object(disk, "CHUNK", 5):
            obj = self.invoke(self.local, "--json", "--verify")
        self.assertEqual(obj["hashed_files"], 2)
        self.assertEqual(obj["extra_logical_bytes"], 0)
        self.assertEqual(len({x["sha256"] for x in obj["files"]}), 2)
        self.assertIn(SHA, [x["sha256"] for x in obj["files"]])

    def test_explicit_folder_and_ollama_can_share_a_root(self):
        put(self.ollama / "blobs" / ("sha256-" + SHA))
        put(self.ollama / "loose.gguf")
        put(
            self.ollama / "manifests/registry.ollama.ai/library/tiny/large",
            json.dumps({"layers": [{"digest": "sha256:" + SHA}]}).encode(),
        )
        obj = self.invoke(self.ollama, "--ollama", "--verify", "--json")
        self.assertEqual(obj["roots"], [str(self.ollama)])
        self.assertEqual((obj["paths"], obj["hashed_files"]), (2, 2))
        self.assertEqual(obj["extra_logical_bytes"], len(MODEL))
        self.assertEqual(
            sorted(x["ollama_tags"] for x in obj["files"]), [[], ["tiny:large"]]
        )

    def test_outside_broken_cyclic_and_special_paths(self):
        other = put(self.root / "elsewhere/secret.gguf")
        link(self.local / "external.gguf", other)
        link(self.local / "broken.gguf", self.local / "missing")
        link(self.local / "loop.gguf", self.local / "loop.gguf")
        link(self.local / "skip-dir", other.parent)
        put(self.local / "bad.gguf", b"data")
        put(self.local / "ordinary.txt")
        if hasattr(os, "mkfifo"):
            os.mkfifo(self.local / "pipe.gguf")
        with patch.object(disk, "read_file", wraps=disk.read_file) as check:
            obj = self.invoke(self.local, "--verify", "--json", status=1)
        self.assertEqual(obj["files"], [])
        self.assertEqual(len(obj["issues"]), 4 + int(hasattr(os, "mkfifo")))
        check.assert_called_once()
        self.assertEqual(check.call_args.args[0], self.local / "bad.gguf")

    def test_file_replaced_late_during_verification_is_excluded(self):
        first = put(self.local / "a.gguf")
        second = put(self.local / "b.gguf")
        read = disk.read_file

        def change(path, sig, *, verify=False):
            result = read(path, sig, verify=verify)
            if verify and path == second:
                put(self.local / "other", MODEL[:-1] + b"B").replace(first)
            return result

        with patch.object(disk, "read_file", side_effect=change):
            obj = disk.scan(self.src, True)
        self.assertEqual(len(obj["issues"]), 1)
        self.assertEqual(obj["paths"], 1)
        self.assertEqual(obj["duplicate_groups"], [])

    def test_sparse_files_dont_trigger_long_reads(self):
        for name in ("left.gguf", "right.gguf"):
            f = put(self.local / name)
            with f.open("ab") as stream:
                stream.truncate(8 * 2**20)
        if (
            not hasattr(f.stat(), "st_blocks")
            or f.stat().st_blocks * 512 >= f.stat().st_size
        ):
            self.skipTest("no sparse block counts")
        with patch.object(disk.hashlib, "sha256", side_effect=AssertionError):
            obj = self.invoke(self.local, "--verify", "--json", status=1)
        self.assertEqual(obj["hashed_files"], 0)
        self.assertLess(obj["allocated_bytes"], obj["logical_bytes"])
        self.assertEqual(obj["logical_bytes"], 16 * 2**20)
        self.assertEqual(len(obj["issues"]), 2)

    def test_partial_read_controls_messages_and_missing_folder(self):
        put(self.ollama / "manifests/host/org/model/latest", b"broken")
        put(self.local / "file\n\x1b[34m.gguf")
        put(self.local / "copy.gguf")
        out, err = self.invoke(
            self.local,
            "--ollama",
            self.root / "missing",
            "--verify",
            "-n",
            "1",
            status=1,
        )
        self.assertNotIn("\x1b", out)
        self.assertNotIn("file\n", out)
        self.assertIn("2 copies", out)
        self.assertIn("2 issues", err)

    def test_environment_fallbacks(self):
        for var in (
            "XDG_CACHE_HOME",
            "HF_HOME",
            "HUGGINGFACE_HUB_CACHE",
            "HF_HUB_CACHE",
        ):
            with patch.dict(os.environ, {var: str(self.root)}, clear=True):
                suffix = {"XDG_CACHE_HOME": "huggingface/hub", "HF_HOME": "hub"}.get(
                    var, ""
                )
                self.assertEqual(disk.hub_cache(), self.root / suffix)
