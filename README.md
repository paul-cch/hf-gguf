# hf gguf

**Check RAM, GPU memory, Mac unified memory and disk space before downloading a GGUF.** This extension for the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli-extensions) can also [reuse a file across quantizations](#can-i-reuse-a-file-when-i-switch-quantizations), [find duplicate files](#do-i-have-the-same-gguf-twice), [compare tensor formats](#what-changed-between-these-two-ggufs) and print a command to run the model in llama.cpp.

[Try it in your browser](https://huggingface.co/spaces/paulccg/which-gguf) · [See the measurements](https://huggingface.co/datasets/paulccg/which-gguf) · [Which GGUF? source](https://github.com/paul-cch/which-gguf)

## Install

With a recent `hf` on your PATH, review the [planner](hf_gguf.py), [comparison code](hf_gguf_diff.py), [table checker](hf_gguf_tables) and [local file scan](hf_gguf_scan.py), then install the extension from GitHub.

```sh
hf extensions install paul-cch/hf-gguf
hf gguf --disk
```

The first `hf gguf` query downloads a small index from Hugging Face. It leaves the model weights on the Hub. The extension reads the amount of installed RAM locally and reserves up to 3 GiB in CPU mode or 4 GiB in Mac mode. Choose a different machine with `--memory` or leave more room for other apps with `--reserve`.

## Will a public GGUF fit my GPU?

Install [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) with your GPU backend and put `llama-fit-params` on your PATH. Run `hf extensions update gguf` if you have an older version. Try this if you have 12 GiB of usable system RAM and 6 GiB of usable VRAM. The tool prints a pinned download and a `llama-server` command if a setting fits. It leaves the weights on the Hub.

```sh
hf gguf fit unsloth/Muse-Glimmer-1.5-30B-GGUF --quant UD-IQ3_XXS -c 32k --kv q8_0/q4_0 --ram 12 --vram 6
```

[Compare the results at 26 and 27 GPU layers](https://paul-cch.github.io/which-gguf/device/#pick). Software Vulkan needed 6,100 MiB and 6,306 MiB respectively. The second setting was 162 MiB over budget. Your backend can differ.

- Use `--pick` in place of both budgets to detect available memory. It assumes shared memory and also checks the device limit. Each automatic budget reserves at least 1 GiB or 10%, whichever is larger.
- Use `--unified 12` on a Mac with 12 GiB available for the model. For CPU only, use `--device none --ram 12`.
- For an existing file, try `hf gguf fit --file ./model.gguf --offline --pick`.
- Add `--json` for the measured settings and the choice. If no setting fits, the command exits with code 3 and reports the nearest request. [Search rules and checks](https://github.com/paul-cch/which-gguf/tree/v1.11.0/tools/fit#pick-a-split)

### Check another public file

In a folder without a `fit.json`, try three settings on Magnitude’s Glimmer at 32K with Q8 keys and Q4 values.

```sh
hf gguf fit --hub magnitudedev/Muse-Glimmer-1.5-30B-GGUF:IQ3_XXS -c 32k --kv q8_0/q4_0 --gpu-layers 0,26,all --save fit.json
```

[Open fit.json locally](https://paul-cch.github.io/which-gguf/device/). Enter your available RAM and VRAM after leaving room for other apps. The viewer shows which of the three layer requests fit. To check a specific revision, replace `magnitudedev/Muse-Glimmer-1.5-30B-GGUF:IQ3_XXS` with a full public GGUF URL. You can also check an existing download offline.

```sh
hf gguf fit --file ./model.gguf --offline -c 8k --gpu-layers 0,8,all
```

`--hub` reads up to 32 MiB from part one and 1 MiB from each other part. A prefix can include weight bytes. It uses public metadata without credentials, creates temporary sparse files and runs your local planner. Only use sources you trust. A CPU build can only plan for CPU. This measures planned allocations. Actual peak usage and speed depend on your setup.

[Try the file in your browser](https://paulccg-which-gguf.static.hf.space/inspect.html#url=https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/blob/a0b873f58bfa56735dbf948ca50f84178e1c7754/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf&ctx=32768&kv=q8_0%3Aq4_0) · [Read the method and full-file checks](https://github.com/paul-cch/which-gguf/tree/v1.11.0/tools/fit)

### How many GPU layers will fit?

Use `--gpu-layers 0..45` to check each setting from 0 to 45. The [Nanbeige 4.3 3B example](https://paul-cch.github.io/which-gguf/nanbeige/) uses a Q5_1 cache and turns CPU repacking off. Start in a folder without a `fit.json`.

```sh
hf gguf fit --hub https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/Nanbeige4.3-3B-Q4_K_M.gguf -c 16384 --kv q5_1 --gpu-layers 0..45 --no-repack --save fit.json
```

[Open your report](https://paul-cch.github.io/which-gguf/nanbeige/#local) to see which layer requests stay within your RAM and VRAM budgets. For other models, use the [general viewer](https://paul-cch.github.io/which-gguf/device/). A range can cover up to 129 counts. Use `--kv q8_0/q5_1` for Q8_0 keys and Q5_1 values if your model and backend support that combination.

## Can I reuse a file when I switch quantizations?

**You can skip 135.17 GB** when switching Unsloth’s DeepSeek V4.1 Flash 1214 from UD-IQ2_XXS to UD-Q2_K_XL. Part 6 of the first build contains the same lookup table as part 7 of the second. You still need the other six files, **199.62 GB** in total. Preview that switch without downloading anything.

```sh
hf gguf switch --from unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ2_XXS \
  --to deepseek/unsloth/UD-Q2_K_XL
```

`switch` uses a bundled index of Qwen4 and DeepSeek 1214 files. It works offline on the first run. Use `hf extensions update gguf` if you installed an earlier version.

```sh
hf gguf switch --list
hf gguf switch --cached
hf gguf switch --cached --to deepseek/ISTA-DASLab/GSQ-RCO-IQ2_XXS --keep-free 20
hf gguf switch --file ./table.gguf --prove
```

1. **Find a candidate.** `--cached` checks known blob names, sizes and GGUF headers in your Hub model cache, including links to the shared Xet store. A hit is provisional. For a separate download, point `--file` at the part containing the table. The checker reads the whole file once to verify its SHA-256. Add `--prove` to reproduce the other published hashes using the same tensor data. This can take several minutes.
2. **Choose a destination.** Use an ID from `--list` or `OWNER/REPO:QUANT`. With `--to` the default output includes a preview command ending in `--dry-run`. `--keep-free 20` withholds the command if fetching every remaining part would leave less than 20 GiB on the **current folder’s drive**. Leave extra room for temporary files.
3. **Review the download.** Add `--fetch-command` to print the Linux or macOS shell steps. The extension never runs them. Use a fresh folder and check the table path first. The steps verify the full local SHA-256 before `hf download` and run `llama-fit-params` with `--ple`. Keep the table in place and use the same `-m` and `--ple` paths with `llama-cli`.

A matching format or file size alone can be misleading. The [comparison](https://paul-cch.github.io/which-gguf/reuse/) covers 1,054 switches checked with header-only CPU plans in llama.cpp b13638. The checks establish table compatibility and estimated allocations. They don’t measure generation speed or quality. [Read the method](https://github.com/paul-cch/which-gguf/tree/f863af3f3b501ebfee2ea9eb47bee77a3ebd5325/tools/table_reuse) or [verify the bundled index](tools/sync_tables.py).

For scripts, `--json` includes byte counts, checksums and any local paths. Keep that output private. `switch` exits with 1 if it finds no match or the disk check fails, and 2 for invalid input or a failed verification.

## What fits on a Mac?

Add `--device mac` to a text query. This uses the Apple M3 reference even when you run the command on another platform. Set `-m` to model a different machine. The first query in Mac mode fetches a separate checksummed table. With an older installation, run `hf extensions update gguf` first.

```sh
hf gguf --device mac -m 16 --reserve 4 -c 32k
hf gguf --device mac unsloth/Qwen3.5-9B-GGUF:Q4_K_M -m 24 -c 32k --kv q8_0 --disk
hf gguf --device mac ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF:MXFP4 -m 64 -c 32k --kv q8_0 --json
```

The last example adds 50,444 MiB on Metal, 844 MiB on the host and 2 MiB for rounding. This leaves 9.91 GiB of the 60 GiB budget. Each result names the llama.cpp version used. Startup, macOS and the driver can need more space. A plan includes text only. Image projectors and MTP are available in CPU mode.

[Compare two Mac sizes](https://paul-cch.github.io/which-gguf/mac/) · [Check the method](https://github.com/paul-cch/which-gguf/tree/main/tools/metal)

## Can I split a model between GPU and RAM?

Give `hf gguf moe` the VRAM available on one discrete GPU and the system RAM available after reserves. Both are in GiB. You can search all 614 mixture-of-experts builds or name a file. The first call downloads a separate checksummed index from GitHub.

```sh
hf gguf moe --vram 7 --ram 20 -c 32k
hf gguf moe unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS --vram 7 --ram 20 -c 32k --json
```

With F16 keys and values the Inkling file fits both budgets on paper with a 4 GiB expert cache. A 5 GiB request goes 5.23 MiB over the VRAM budget. The routed weights stay in system RAM. Set `--cache 5120` to check that specific request in MiB. By default the command picks the largest tested request that fits without a cache warning.

The estimates use llama.cpp b13638 with software Vulkan. Check your own GPU before downloading weights. [Compare the plans](https://paul-cch.github.io/which-gguf/moe/) or [read the method](https://github.com/paul-cch/which-gguf/tree/v1.7.0/tools/moe).

## How many tokens can I fit in RAM?

```sh
model=unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ3_XXS
hf gguf context "$model" -m 16 --reserve 3
hf gguf context "$model" -m 16 --kv q8_0:q4_0 --context 6321 --json
hf gguf context "$model" -m 20 --mode batch --csv > glimmer-scoring.csv
```

At 16 GiB with 3 GiB kept free, the plan fits 51,968 chat tokens with F16. Switch to Q8 keys and Q4 values and it fits 133,376. For this file the cache grows quickly until 2,304 tokens, then much more slowly. [See the curves](https://paul-cch.github.io/which-gguf/context-length/) and [check the accuracy trade-off](https://paul-cch.github.io/which-gguf/kv-cache/).

1. Use `OWNER/REPO:QUANT` or a public GGUF link, including a link to a later part of a split model. The same file links work in `hf gguf` and `hf gguf diff`. The lookup uses the indexed revision. A different commit or a file outside the snapshot returns an error.
2. Leave out `--context` to compare the longest planned chat window for every supported cache pair. The grid starts at 2,048 tokens. It ends at the lower of the file’s limit and 262,144 tokens. A request between steps rounds up, so 6,321 becomes 6,400.
3. Use `--mode batch` for one chunk of text in llama-perplexity b13638. It keeps scores for half the window. At the same length that can take far more memory than chat. Use `--mode library` to compare only the buffers in the standard picker.
4. The JSON object contains a `results` list. Check `fits` for the requested length. A null `max_tokens` means no step fits. A true `noncontiguous_fit` means that some shorter windows exceed the budget. The CSV lists each length and cache pair. Use `--kv` with `--command` to get one local launch command. Put all GGUF parts together in the working directory first.

These are estimates for one text sequence on CPU. Keep room for peak memory and include the reply in your window. [Read the method](https://github.com/paul-cch/which-gguf/blob/v1.6.0/tools/cache_study/contexts.md).

## Do I have the same GGUF twice?

Start with a quick scan. It lists the largest files, counts links to the same file once and tells you how many bytes a full comparison would read. The scan runs locally. It never writes to the model folders, deletes files or sends paths anywhere.

```sh
hf gguf scan
hf gguf scan --hub --ollama
hf gguf scan --hub --ollama --verify
```

The first command checks the [Hugging Face model cache](https://huggingface.co/docs/huggingface_hub/guides/manage-cache). The second adds [Ollama](https://docs.ollama.com/faq#where-are-models-stored). The third reads files with matching sizes and compares SHA-256 digests. It can take several minutes on a large drive. Leave out `--ollama` if you only use the Hub.

**Using LM Studio or a separate folder?** Pass the actual model directory. With explicit directories, add `--hub` to include Hugging Face. Use the same command with `--json` to see every file and alias. The report contains local paths and model names, so keep it private.

```sh
hf gguf scan --hub "/path/to/your/models" --verify
```

**No installation needed for the scan.** Download [hf_gguf_scan.py](https://github.com/paul-cch/hf-gguf/releases/download/v1.4.0/hf_gguf_scan.py) and review it. Run `python3 -IB hf_gguf_scan.py --hub --ollama` with Python 3.10 or later. This single file uses only the standard library. The other commands require the extension.

### Reading the numbers

1. **Paths** include multiple snapshot revisions and renamed hard links. All paths to the same file on the same filesystem count once toward the total. For instance, four snapshot entries and one hard link can refer to a single file.
2. **Logical size** is the sum of those distinct files’ lengths. **Allocated blocks** use the filesystem’s block count when available. Sparse files can occupy far less space than their length. Reflinks, compression and shared storage can also change the space you would recover.
3. **Verified copies** have the same length and the same SHA-256 digest. If three distinct files match, the report counts two extra copies. It compares all their bytes, even when the file names differ. A single split shard can match across two different models. [Check which parts each model needs](https://paul-cch.github.io/which-gguf/identify/#reuse) before changing anything.
4. **Partial results** list inaccessible paths, broken links, files that changed during a read and skipped comparisons. A scan exits with 0 for a complete result, 1 for a partial result and 2 for invalid arguments. A successful scan can include duplicates.

### What gets read

The scan looks for `.gguf` files and Ollama blobs named by digest. It checks the four-byte GGUF signature, which alone cannot establish that the model is complete or usable. The Hub scan reads named files under model snapshots. It follows file links inside the selected directories, including the Hub’s shared Xet blobs. Directory links, orphan Hub blobs, unfinished downloads and files belonging to other datasets are outside the default scan.

Use `HF_HUB_CACHE` and `OLLAMA_MODELS` to select custom locations. The Ollama default is `~/.ollama/models`, falling back to `/usr/share/ollama/.ollama/models` on Linux. With `--ollama`, the scan also reads small local manifests to label directly referenced blobs. A label means a manifest points to a file. Only `--verify` compares contents across files. The scan skips full reads when the reported allocated bytes fall below the file size. Use local, fully downloaded folders to avoid triggering a cloud drive’s sync.

If you decide to remove a model, use its owner’s cache or model manager. Deleting a blob by hand can break several working models.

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

1. **RAM** adds weight, context and compute allocations for one CPU process by default. Mac mode uses one shared pool for Metal and host memory. Vision plans include the image encoder and any change in microbatch size. Token budgets include the prompt, reply and images. The text and vision commands use two CPU threads and repack the weights. MTP uses four threads with repacking off, so compare its totals with the MTP baseline. All three use CPU only. The repacked buffers depend on CPU features and the llama.cpp build. Actual peak usage can differ.
2. **Spare** subtracts that total and the reserve from your memory budget. Less than 0.5 GiB spare is a tight fit. The detected budget uses physical memory rounded down to a quarter GiB, capped by a visible Linux cgroup memory limit when available. It cannot see all VM limits or predict other apps’ usage.
3. **Search** uses a [fixed snapshot](https://huggingface.co/datasets/paulccg/which-gguf) of 2,185 builds from 157 repositories. Name searches return fitting options. An exact indexed repository also shows a result when it exceeds your budget. The default picks one file per model, preferring familiar four-bit formats. The order follows the index snapshot. It does not rank model quality.
4. **Scripts** can use `--json` for an array or `--command` for a POSIX shell command. Exit code 0 means at least one plan fits, 1 means no matching fit, and 2 means invalid input or an index error. The top-level `status` describes RAM. With `--disk`, check `disk.status` and `disk.missing_bytes` too. A null `command` means the plan failed a check.

## Data and privacy

The [planner](https://github.com/paul-cch/which-gguf/blob/v1.11.0/which_gguf.py) verifies the SHA-256 digest of each index. Index searches and machine details stay on your machine. A live `fit --hub` request sends the public repository and filenames to Hugging Face. It saves those names in the JSON report. The optional links put the selected plan in the URL fragment. Anyone receiving that link can see the model and memory settings.

`--offline` disables index downloads. Cache the text, vision, MTP, context length, expert cache or comparison index you need by running the relevant command online once. The parent `hf` CLI can make its own extension update checks. For an isolated installation, use Python 3.10+ and `python3 -m pip install .` inside a virtual environment. Run `hf-gguf --offline`, `hf-gguf fit --file ./model.gguf --offline`, `hf-gguf context --offline`, `hf-gguf moe --offline` or `hf-gguf diff --offline` directly to avoid the parent CLI. Run the tests with `python3 -m unittest discover -s tests`.

Community extension from [Which GGUF?](https://github.com/paul-cch/which-gguf) · [MIT](LICENSE)
