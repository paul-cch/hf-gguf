"""A small two-shard fixture keeps comparison and cache tests entirely offline."""

import csv
import gzip
import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import hf_gguf
import hf_gguf_diff as diff


def fixture():
    common, a, b = [c * 64 for c in "abc"]
    repo = "example/Tiny-GGUF"
    return {
        "schema": 1,
        "snapshot": "2026-12-23",
        "types": [["Q4_0", 32, 18], ["Q8_0", 32, 34], ["F32", 1, 4]],
        "shapes": [
            ["token_embd.weight", 32, 1, 1, 1],
            ["blk.0.ffn_gate_exps.weight", 32, 1, 1, 1],
            ["output.weight", 32, 1, 1, 1],
            ["output.weight", 64, 1, 1, 1],
            ["blk.0.attn_q.weight", 32, 1, 1, 1],
            ["blk.0.ffn_down_shexp.weight", 32, 1, 1, 1],
        ],
        "parts": {
            common: [64, 32, 192, [2]],
            a: [64, 32, 160, [256, 512, 1024]],
            b: [64, 32, 224, [257, 768, 1280]],
        },
        "builds": [
            ["Tiny", repo, "1" * 40, "Q4", "tiny", [[common, "a/p1"], [a, "a/p2"]]],
            ["Tiny", repo, "1" * 40, "Q8", "tiny", [[common, "b/p1"], [b, "b/p2"]]],
            ["Tiny", "other/Tiny", "2" * 40, "Q8", "tiny", [[common, "p1"], [b, "p2"]]],
        ],
    }


class CompareTest(unittest.TestCase):
    a = "example/Tiny-GGUF:Q4"

    def invoke(self, *args, status=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.object(diff, "load_index", return_value=fixture()),
            patch.object(hf_gguf.plans, "load_index", side_effect=AssertionError),
            patch.object(hf_gguf, "ram", side_effect=AssertionError),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            result = hf_gguf.main(["diff", *args])
        self.assertEqual(result, status, stderr.getvalue())
        return stdout.getvalue(), stderr.getvalue()

    def test_accounting_by_name_and_hash(self):
        out, _ = self.invoke(self.a.lower(), "q8", "--json")
        x = json.loads(out)
        self.assertEqual(
            x["counts"], {"same": 1, "changed": 1, "shape": 1, "added": 1, "removed": 1}
        )
        self.assertEqual(x["matched_elements"], 64)
        self.assertEqual(x["changed_elements"], 32)
        self.assertEqual(x["file_change_bytes"], 64)
        self.assertEqual(x["tensor_change_bytes"], 34)
        self.assertEqual(x["overhead_change_bytes"], 30)
        self.assertEqual(x["shared_files"], 1)
        self.assertEqual(x["shared_bytes"], 192)
        self.assertEqual(x["b_only_bytes"], 224)
        self.assertEqual(x["a"]["key"], self.a)
        self.assertEqual(x["b"]["file_bytes"], x["b_only_bytes"] + x["shared_bytes"])
        self.assertEqual(x["snapshot"], fixture()["snapshot"])
        rows = {r["tensor_name"]: r for r in x["rows"]}
        self.assertEqual(rows["output.weight"]["a_file_offset"], 96)
        self.assertEqual(rows["output.weight"]["b_file_offset"], 128)
        self.assertEqual(rows["blk.0.attn_q.weight"]["b_type"], None)

    def test_group_scope_and_browser_link(self):
        out, _ = self.invoke(self.a, "other/Tiny:Q8", "--group", "experts", "--json")
        x = json.loads(out)
        self.assertEqual(len(x["rows"]), 1)
        self.assertEqual(x["formats_a"], {"Q4_0": 1})
        self.assertEqual(x["formats_b"], {"Q8_0": 1})
        self.assertEqual(x["tensor_change_bytes"], 16)
        self.assertEqual(x["file_change_bytes"], 64)
        self.assertEqual(x["matched_elements"], x["changed_elements"])
        self.assertEqual(
            parse_qs(urlsplit(x["link"]).fragment),
            {"a": [self.a], "b": ["other/Tiny:Q8"], "group": ["experts"]},
        )
        out, _ = self.invoke(self.a, "Q8", "--group", "lookup")
        self.assertIn("A  none", out)
        self.assertNotIn("%", out.split("https:")[0])

    def test_csv_rows_and_reversal(self):
        out, _ = self.invoke(self.a, "Q8", "--csv", "--limit", "1")
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual(len(rows), 5)
        self.assertEqual(tuple(rows[0]), diff.FIELDS)
        self.assertEqual(
            {r["category"] for r in rows},
            {"head", "token", "shared", "experts", "attention"},
        )
        self.assertEqual(sum(int(r["change_bytes"]) for r in rows), 34)
        out, _ = self.invoke("example/Tiny-GGUF:Q8", "Q4", "--json")
        inverse = json.loads(out)
        self.assertEqual(inverse["file_change_bytes"], -64)
        self.assertEqual(inverse["b_only_bytes"], 160)
        self.assertEqual(inverse["tensor_change_bytes"], -34)
        out, _ = self.invoke(self.a, "Q4")
        self.assertIn("Files unique to B: 0 B", out)
        self.assertNotIn("Largest changes", out)

    def test_input_errors_and_layout_guards(self):
        for a, b in [
            ("bad", "Q8"),
            (self.a, "no-such-label"),
            (self.a, "other/Unknown:Q8"),
        ]:
            out, err = self.invoke(a, b, status=2)
            self.assertFalse(out)
            self.assertIn("hf gguf", err)
        doc = fixture()
        part = doc["parts"]["b" * 64]
        part[2] += 32
        with self.assertRaisesRegex(ValueError, "offsets"):
            diff.layout(doc, doc["builds"][0])
        part[-1].append(256)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            diff.layout(doc, doc["builds"][0])

    def test_anonymous_cache_integrity_and_offline(self):
        packed = gzip.compress(json.dumps(fixture()).encode(), mtime=0)
        expected = hashlib.sha256(packed).hexdigest()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, XDG_CACHE_HOME=folder, HF_HUB_OFFLINE="0"),
            patch.object(diff, "LENGTH", len(packed)),
            patch.object(diff, "DIGEST", expected),
            patch.object(diff, "urlopen") as fetch,
        ):
            target = Path(folder) / "which-gguf" / (expected + ".bin")
            with self.assertRaisesRegex(ValueError, "Missing"):
                diff.load_index(True)
            with (
                patch.dict(os.environ, HF_HUB_OFFLINE="1"),
                self.assertRaisesRegex(ValueError, "Missing"),
            ):
                diff.load_index()
            fetch.assert_not_called()
            fetch.return_value = io.BytesIO(packed + b"\0")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                diff.load_index()
            self.assertFalse(target.exists())
            fetch.reset_mock()
            fetch.return_value = io.BytesIO(packed)
            for offline in (False, True, False):
                self.assertEqual(diff.load_index(offline), fixture())
            fetch.assert_called_once_with(diff.INDEX_URL, timeout=25)
            self.assertEqual(target.read_bytes(), packed)
            target.write_bytes(b"X" + packed[1:])
            with (
                patch.object(diff.gzip, "decompress", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, "SHA-256"),
            ):
                diff.load_index()
            self.assertEqual(fetch.call_count, 1)
