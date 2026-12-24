"""Mac planning through the extension, including local and cached commands."""
import io
import json
import shlex
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import hf_gguf as cli

REPO = "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"
CASE = [REPO + ":MXFP4", "--device", "mac", "--kv", "q8_0", "-c", "32k", "--offline"]


def run(memory, *opts):
    # Use the ten measured 32K Q8_0 fields with synthetic file metadata.
    # This keeps the extension tests independent of the downloaded index.
    part = {"path": "example.gguf", "bytes": 4096, "sha256": "1" * 64}
    build = {"quant": "MXFP4", "profile": 0, "model_bytes": 2048, "context_limit": 32768, "files": [part]}
    source = {"repo": REPO, "name": "Example", "base_model": "base/Example", "variants": [build], "revision": "2" * 40}
    index = {"sources": [source], "snapshot": "fixture", "profiles": [{"q8_0": {"32768": [512, 512]}}]}
    metal = {
        "builds": {CASE[0]: [13638, 0]},
        "profiles": [{"q8_0": {"32768": [50075, 226, 142, 50444, 816, 0, 28, 844, 53779474688, 53731998016]}}],
        "versions": {"13638": "3" * 40},
    }
    with (
        redirect_stdout(io.StringIO()) as out,
        patch.object(cli.plans, "load_index", return_value=index),
        patch.object(cli.plans, "metal_index", return_value=metal),
    ):
        status = cli.main([*CASE, "-m", str(memory), "--json", *opts])
    return status, json.loads(out.getvalue())[0]


class MacTest(unittest.TestCase):
    def test_limit_withholds_over_budget_command(self):
        status, row = run(54)
        self.assertEqual(status, 1)
        self.assertEqual(row["reserve"], 4)
        self.assertEqual(row["status"], "over")
        self.assertEqual(row["total_bytes"], 51290 * 2**20)
        self.assertEqual(row["plan_bytes"], 53779474688)
        self.assertEqual(row["chat_bytes"], 53731998016)
        self.assertEqual(row["plan_minus_chat_bytes"], 47476672)
        self.assertIsNone(row["command"])
        status, row = run(54.25)
        self.assertEqual(status, 0)
        self.assertEqual(row["status"], "tight")
        self.assertEqual(row["reference"], "Apple M3")
        self.assertIn("device=mac", row["url"])
        self.assertIn("-ngl all -dev MTL0", row["command"])
        self.assertEqual(shlex.split(row["command"]).count("-t"), 1)
        self.assertIn("--no-mmproj", row["command"])

    def test_cached_launch_preserves_offload(self):
        with patch("hf_gguf.cache_entry", return_value=("cached", "/local/example model.gguf")):
            status, row = run(64, "--cached")
        self.assertEqual(status, 0)
        cmd = shlex.split(row["command"])
        self.assertTrue("--offline" in cmd and "--no-mmproj" in cmd)
        self.assertEqual(cmd[cmd.index("-ngl") + 1], "all")
        self.assertEqual(cmd[cmd.index("-dev") + 1], "MTL0")
        self.assertEqual(cmd[cmd.index("-m") + 1], "/local/example model.gguf")
        self.assertNotIn("download", cmd)

    def test_check_pools_before_incompatible_options(self):
        for opt in ("--mtp", "--vision"):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                cli.arguments([*CASE, "-m", "64", opt])
