"""The device check delegates without loading the memory or disk catalog."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import hf_gguf


class Fit(unittest.TestCase):
    def test_pinned_url_and_cache_options_are_forwarded(self):
        target = "https://huggingface.co/example/model/blob/" + "a" * 40 + "/Q4_K_M.gguf"
        args = ["--hub", target, "-c", "32k", "--kv", "q8_0/q4_0",
                "--gpu-layers", "0,26,all", "--save", "fit.json"]
        with patch("hf_gguf.ram", side_effect=AssertionError), patch(
            "which_gguf_device.main", return_value=0
        ) as run:
            self.assertEqual(hf_gguf.main(["fit", *args]), 0)
        run.assert_called_once_with(args, prog="hf gguf fit")

    def test_offline_never_checks_a_link(self):
        with patch("which_gguf_device.shutil.which", return_value="llama-fit-params"), patch(
            "which_gguf_hub.load", side_effect=AssertionError
        ), redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as result:
            hf_gguf.main(["fit", "--hub", "example/model:Q4_K_M", "--offline"])
        self.assertIn("needs network access", err.getvalue())
        self.assertEqual(result.exception.code, 1)

    def test_help_names_the_extension(self):
        with redirect_stdout(io.StringIO()) as text, self.assertRaises(SystemExit) as result:
            hf_gguf.main(["fit", "--help"])
        self.assertIn("hf gguf fit", text.getvalue())
        self.assertIn("--save", text.getvalue())
        self.assertIn("--no-repack", text.getvalue())
        self.assertIn("q8_0/q5_1", text.getvalue())
        self.assertIn("0..45", text.getvalue())
        for option in ("--pick", "--ram", "--vram", "--unified"):
            self.assertIn(option, text.getvalue())
        self.assertEqual(result.exception.code, 0)

    def test_no_fit_status_and_explicit_budgets_are_forwarded(self):
        args = ["fit", "owner/repo", "--ram", "12", "--vram", "6", "--json"]
        with patch("which_gguf_device.main", return_value=3) as run:
            self.assertEqual(hf_gguf.main(args), 3)
        run.assert_called_once_with(args[1:], prog="hf gguf fit")
