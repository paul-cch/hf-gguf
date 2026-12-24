# hf gguf

**Compare two GGUFs and check RAM and disk space before downloading.** This extension for the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli-extensions) shows which tensors change, counts files you already have and prints a command to run a model in llama.cpp.

[Try it in your browser](https://huggingface.co/spaces/paulccg/which-gguf) · [See the measurements](https://huggingface.co/datasets/paulccg/which-gguf) · [Which GGUF? source](https://github.com/paul-cch/which-gguf)

## Install

With a recent `hf` on your PATH, review the [planner](hf_gguf.py) and [comparison code](hf_gguf_diff.py) and install the extension from GitHub.

```sh
hf extensions install paul-cch/hf-gguf
hf gguf --disk
```

The first memory query downloads a small index from Hugging Face. **No model weights are downloaded.** The extension reads the amount of installed RAM locally and reserves up to 3 GiB by default. Choose a different machine with `--memory` or leave more room for other apps with `--reserve`.

## What changed between these two GGUFs?

```sh
hf gguf diff unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-Q4_K_XL UD-Q8_K_XL
```

The Q8 download is 4.64 GB larger. Exactly 394 tensors switch from Q8_0 to BF16, accounting for the entire difference. The routed experts stay in MXFP4. [Open this pair in GGUF Diff](https://paul-cch.github.io/which-gguf/gguf-diff/#a=unsloth%2FNemoChonk-Nano-95B-A7B-Preview-GGUF%3AUD-Q4_K_XL&b=unsloth%2FNemoChonk-Nano-95B-A7B-Preview-GGUF%3AUD-Q8_K_XL).

Use an exact repository and label for the first build. Give the second label on its own or specify another repository. Compare just the routed experts, save a tensor directory or inspect the file hashes.

```sh
hf gguf diff unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-Q3_K_XL UD-Q4_K_XL --group experts
hf gguf diff unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL UD-Q5_K_XL --csv > qwen4.csv
hf gguf diff unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ1_S UD-IQ1_M --offline --json
```

1. **File sizes** cover all parts. In the last example the total grows by 17.42 GB. The two builds share one 110.60 GB file by SHA-256. If you have the first build, 139.81 GB of the second consists of files absent from the first. Actual transfers depend on your cache, file paths and chunk reuse. Use [the disk check](#can-i-download-it-and-still-have-20-gib-free) for your machine.
2. **Tensor groups** narrow the counts and per-tensor rows. `experts` covers routed experts and `shared` covers shared experts. Other groups include `attention`, `token`, `head`, `lookup` and `other`. File totals always refer to the full builds. Only matching tensor names and shapes enter the percentage of values that changed type.
3. **Output** shows the five biggest changes by default. Use `-n 10` to see ten. Both `--json` and `--csv` include all selected tensors. JSON also includes file hashes, repository revisions and a browser link. Matching layouts do not establish equal weights, speed or quality.

The first comparison fetches a [1.86 MB index](https://github.com/paul-cch/which-gguf/blob/4e40bd0ed898876da4b56fd31cea73fa6bf30625/docs/gguf-diff/layouts.bin) from GitHub and checks its SHA-256 before decompressing. Later comparisons reuse the local copy. The 23 December 2026 snapshot covers [2,185 builds](https://github.com/paul-cch/which-gguf/tree/4e40bd0ed898876da4b56fd31cea73fa6bf30625/tools/gguf_diff). To compare other files, [open the browser tool](https://paul-cch.github.io/which-gguf/gguf-diff/).

## Can I download it and still have 20 GiB free?

```sh
hf gguf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M -m 48 --keep-free 20
```

This two-part model needs 32.77 GiB on disk. With 48 GiB of RAM it fits at 8K. If the disk has 30 GiB free and neither part is cached, the extension shows the shortfall and withholds the download command. Changing the context can save RAM but won’t shrink either file.

1. **Disk** is the full file size. **New** counts missing parts at the pinned revision. The check includes the image encoder with `--vision` and any separate draft with `--mtp`. It reads paths and sizes without hashing the weights.
2. **`--disk`** checks free space on the [Hub cache](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) volume and keeps 2 GiB free by default. **`--keep-free 20`** turns on the check and changes that disk reserve. Set `HF_HUB_CACHE` before running both the check and the command if the cache belongs on another drive.
3. **Run commands** in this mode use the Hub cache directly. They skip cached shards and ask `hf` for cached paths in offline mode. If an existing part has the wrong size, inspect it with [`hf cache verify`](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) first. The extension leaves the files alone.

Each row assumes you download just that choice. The estimate counts whole missing files. Resumed or shared content can cost less. Temporary data, quotas, separate mounts and concurrent downloads can change how much space you actually need. Run the check again if your free space changes.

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
4. **Scripts** can use `--json` for an array or `--command` for a POSIX shell command. Exit code 0 means at least one plan fits, 1 means no matching fit, and 2 means invalid input or an index error. The top-level `status` describes RAM. With `--disk`, check `disk.status` and `disk.missing_bytes` too. A null `command` means the plan failed a check.

## Data and privacy

The [planner](https://github.com/paul-cch/which-gguf/blob/v1.5.1/which_gguf.py) verifies the SHA-256 digest of each index. Queries and machine details stay on your machine. The optional links put the selected plan in the URL fragment. Anyone receiving that link can see the model and memory settings.

`--offline` disables index downloads. Cache the text, vision, MTP or comparison index you need by running the relevant command online once. The parent `hf` CLI can make its own extension update checks. For an isolated installation, use Python 3.10+ and `python3 -m pip install .` inside a virtual environment. Run `hf-gguf --offline` or `hf-gguf diff --offline` directly to avoid the parent CLI. Run the tests with `python3 -m unittest discover -s tests`.

Community extension from [Which GGUF?](https://github.com/paul-cch/which-gguf) · [MIT](LICENSE)
