# hf gguf

**Check how much RAM a GGUF will need before you download it.** This extension for the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli-extensions) finds files that fit your CPU memory, compares KV cache settings and prints the command to run them in llama.cpp.

[Try it in your browser](https://huggingface.co/spaces/paulccg/which-gguf) · [See the measurements](https://huggingface.co/datasets/paulccg/which-gguf) · [Which GGUF? source](https://github.com/paul-cch/which-gguf)

## Install

With a recent `hf` on your PATH, review the [extension code](hf_gguf.py) and install it from GitHub.

```sh
hf extensions install paul-cch/hf-gguf
hf gguf
```

The first query downloads a small index from Hugging Face. **No model weights are downloaded.** The extension reads the amount of installed RAM locally and reserves up to 3 GiB by default. Choose a different machine with `--memory` or leave more room for other apps with `--reserve`.

## Get a 128K context on a 16 GiB machine

```sh
hf gguf unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M -m 16 -c 128K
```

The file takes only 2.33 GiB on disk. The default cache alone takes 18 GiB. Keep the weights and change the cache with `--kv q8_0`.

| KV cache | Planned RAM | Spare after reserving 3 GiB |
|---|---:|---:|
| F16 | 20.43 GiB | −7.43 GiB |
| Q8_0 | 12.00 GiB | +1.00 GiB |
| Q4_0 | 7.50 GiB | +5.50 GiB |

```sh
hf gguf unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M -m 16 -c 128K --kv q8_0
```

The second command prints a pinned `hf download` followed by a `llama-cli` command. Review the model terms before running them in an empty directory. Compressed caches can affect output quality. Use a llama.cpp build with Flash Attention and support for your selected cache types.

## Check files you already have

```sh
hf gguf --cached
hf gguf --cached --offline -c 32K
```

This checks for all parts of an indexed build in the [Hugging Face cache](https://huggingface.co/docs/huggingface_hub/guides/manage-cache), including the projector when you add `--vision`. It matches the snapshot revision, file paths and byte counts. It skips unrelated repositories, other revisions and incomplete downloads. It does not read the weights or verify their contents. The local run command includes file paths from your machine. Check them before sharing terminal output.

Downloaded to a custom directory? Use the [local file inspector](https://paulccg-which-gguf.static.hf.space/inspect.html) to read the GGUF header directly in your browser.

## Check multi-token prediction

```sh
hf gguf ggml-org/Qwen3.5-0.8B-GGUF:Q8_0 --mtp -m 8
hf gguf ggml-org/gemma-4-E2B-it-GGUF:Q4_0 --mtp -c 32K --all -m 8
hf gguf --cached --mtp --draft-max 4
```

The first build carries its own prediction block. The second can use three different draft files. At 32K with F16 KV and at most two draft tokens, the Gemma Q4_0 assistant adds 41.6 MiB of CPU buffers. Use `--draft-file` with an exact path or SHA-256 to select a specific assistant.

**Gemma 4 correction in 1.1.1.** If you used version 1.1.0, run `hf extensions update gguf` and repeat the MTP lookup online once. The [updated table](https://github.com/paul-cch/which-gguf/tree/v1.5.1/tools/mtp#gemma-4-memory-correction) uses llama-server’s default sliding window. At 128K, the Gemma Q4_0 pair above needs 3.48 GiB of CPU buffers. The old table showed 5.00 GiB.

The command uses llama-server with one slot. Both model and draft must be present in the pinned snapshot for a cached pair to appear. The check covers text-only CPU plans. [Inspect other files](https://paul-cch.github.io/which-gguf/mtp/) or [test whether drafting helps on your CPU](https://github.com/paul-cch/which-gguf/blob/main/tools/mtp/benchmark.md).

## More examples

```sh
# See the smallest matching files, including options below four bits.
hf gguf Qwen4 -m 32 --min-bits 3 --all -n 5

# Budget for the text model and a matching vision file together.
hf gguf Qwen4 -m 32 --vision --min-bits 3

# Print just the first fitting command. Nothing is executed.
hf gguf Qwen3.5-4B -m 12 -c 32K --command

# Feed the full plan, pinned revisions and memory breakdown into another program.
hf gguf gemma-3 -m 16 --json

hf gguf --help
hf extensions update gguf
hf extensions remove gguf
```

## How to read the results

1. **RAM** adds weight, context and compute allocations for one CPU process. Vision plans include the image encoder and any change in microbatch size. Token budgets include the prompt, reply and images. The text and vision commands use two CPU threads and repack the weights. MTP uses four threads with repacking off, so compare its totals with the MTP baseline. All three use CPU only. The repacked buffers depend on CPU features and the llama.cpp build. Actual peak usage can differ.
2. **Spare** subtracts that total and the reserve from your memory budget. Less than 0.5 GiB spare is a tight fit. The detected budget uses physical memory rounded down to a quarter GiB, capped by a visible Linux cgroup memory limit when available. It cannot see all VM limits or predict other apps’ usage.
3. **Search** uses a [fixed snapshot](https://huggingface.co/datasets/paulccg/which-gguf) of 2,185 builds from 157 repositories. Name searches return fitting options. An exact indexed repository also shows a result when it exceeds your budget. The default picks one file per model, preferring familiar four-bit formats. The order follows the index snapshot. It does not rank model quality.
4. **Automation** can use `--json` for an array or `--command` for a POSIX shell command. Exit code 0 means at least one plan fits, 1 means no matching fit, and 2 means invalid input or an index error. No command is offered for an over-budget plan.

## Data and privacy

The [planner](https://github.com/paul-cch/which-gguf/blob/v1.5.1/which_gguf.py) verifies the SHA-256 digest of each index. Queries and machine details stay on your machine. The optional links put the selected plan in the URL fragment. Anyone receiving that link can see the model and memory settings.

`--offline` disables the planner’s index downloads. Load the text index and any vision or MTP indexes you need once before using it. The parent `hf` CLI can make its own extension update checks. For an isolated installation, use Python 3.10+ and `python3 -m pip install .` inside a virtual environment. Run `hf-gguf --offline` directly to avoid the parent CLI. Run the tests with `python3 -m unittest discover -s tests`.

Community extension from [Which GGUF?](https://github.com/paul-cch/which-gguf) · [MIT](LICENSE)
