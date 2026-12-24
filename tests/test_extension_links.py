"""Exercise hf gguf through its entry point with an offline two-part index."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import hf_gguf as cli
import hf_gguf_diff as diff

REV = "1" * 40
REPO = "demo/Example-GGUF"
PARTS = [
    dict(path=f"subfolder/q4-{i:05d}-of-00002.gguf", bytes=3, sha256=str(i) * 64)
    for i in (1, 2)
]
URL = f"https://huggingface.co/{REPO}/resolve/{REV}/" + PARTS[1]["path"]
index = {
    "llama_cpp": "fixture",
    "sources": [
        {
            "name": "Example",
            "repo": REPO,
            "base_model": "demo/Example",
            "revision": REV,
            "variants": [
                {
                    "quant": "Q4_K_M",
                    "model_bytes": 8 * 2**30,
                    "profile": 0,
                    "context_limit": 8192,
                    "files": PARTS,
                }
            ],
        }
    ],
    "profiles": [{k: {"8192": [2**30, 2**30]} for k in ("f16", "q8_0", "q4_0")}],
    "counts": {"repositories": 1},
    "snapshot": "fixture",
}


class ExtensionLinks(unittest.TestCase):
    def invoke(self, link, *args):
        with (
            patch.object(cli.plans, "load_index", return_value=index),
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            status = cli.main([link, "--offline", "--json", *args])
        return status, out.getvalue(), err.getvalue()

    def test_memory_disk_and_pinning(self):
        with (
            patch.object(cli, "cache_free", return_value=60 * 2**30),
            patch.object(cli, "cache_entry", return_value=("missing", None)),
        ):
            code, raw, err = self.invoke(
                URL + "?download=true&token=omit", "-m", "16", "--keep-free", "20"
            )
        self.assertEqual(code, 0, err)
        (row,) = json.loads(raw)
        self.assertEqual(row["quant"], "Q4_K_M")
        self.assertEqual(len(row["files"]), 2)
        self.assertIn(REV, row["command"])
        self.assertNotIn("omit", raw + err)
        self.assertIn(PARTS[0]["path"], row["command"])
        self.assertIn(PARTS[1]["path"], row["command"])

    def test_mismatch_and_over_budget(self):
        for spec in (URL.replace(REV, "other"), URL.replace(".gguf", "-other.gguf")):
            code, raw, err = self.invoke(spec + "?token=omit", "-m", "32")
            self.assertEqual(code, 2, err)
            self.assertNotIn("omit", raw + err)
            self.assertEqual(raw, "")
        code, raw, err = self.invoke(URL, "-m", "8")
        self.assertEqual(code, 1, err)
        self.assertIsNone(json.loads(raw)[0]["command"])

    def test_diff_matches_full_paths_without_another_index(self):
        entry = [
            "Example",
            REPO,
            REV,
            "Q4_K_M",
            "test",
            [[f["sha256"], f["path"]] for f in PARTS],
        ]
        store = {"builds": [entry]}
        self.assertEqual(diff.resolve(store, URL), entry)
        with self.assertRaises(ValueError):
            diff.resolve(store, URL.replace(REV, "other"))
