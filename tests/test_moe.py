"""The extension forwards expert cache checks without probing system RAM."""

import io
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

import hf_gguf


class MoE(unittest.TestCase):
    def test_explicit_budgets_and_model_are_unchanged(self):
        args = ["unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS", "--ram", "20",
                "--vram", "7", "-c", "32k", "--cache", "4096", "--json", "--offline"]
        with patch("hf_gguf.ram", side_effect=AssertionError), patch("which_gguf_moe.main", return_value=2) as run:
            self.assertEqual(hf_gguf.main(["moe", *args]), 2)
        run.assert_called_once_with(args, prog="hf gguf moe")

    def test_both_pools_are_required(self):
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()) as err:
            hf_gguf.main(["moe", "--vram", "8"])
        self.assertIn("--ram", err.getvalue())
