# arka (अर्क)

Config-driven synthetic data generation for supervised fine-tuning.

![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

## Why arka

Building SFT datasets usually means writing one-off scripts that are hard to reproduce, debug, or iterate on. Arka replaces that with a single YAML config that declaratively defines the entire pipeline — from seed ingestion through generation, deduplication, quality filtering, and output — with full checkpointing so runs are resumable and every stage produces inspectable artifacts.

## Quick Start

```bash
just setup                        # install deps via uv
export OPENROUTER_API_KEY=sk-...  # or any OpenAI-compatible key
uv run arka --config examples/01-minimal.yaml --run-id quickstart
```

Artifacts land in `runs/quickstart/` and the final dataset at the configured output path. Use `--dry-run` to preview stages without running.

## Arka Studio

Open a local workspace for the configs and runs in one project folder.

```sh
uv run arka view --project examples
```

In **Configurations**, select `00-local-chat.yaml`. Choose **Validate** or **Dry run** to check the input and preview the stages. Choose **Run pipeline** to process the included chat without an API key. Open **Console** to follow the run or interrupt it. To resume, select the original config, enter the same run ID and select **Resume from checkpoints**.

In **Runs**, select a run and a stage. Search kept or dropped records by text or ID. Open a record to see its conversation or PDF text, scores, source and stage history. **Compare** shows changed settings, stage counts and differences between the final records of two completed runs. Version 2 plans also track input file hashes.

Use **New config** to start with a local deduplication pipeline. Select **Load seed data** to set the input path. Select the deduplication step, choose **Add stage**, search for **length** and set the minimum response length. Drag stages or use the move buttons to change their order. Select the export step to choose the format and path.

### Try a change

Choose **Run draft** to test unsaved settings. The run uses a snapshot of the editor contents. Return to **Configurations** in the same tab to keep editing. Save your work before refreshing the browser. Give each experiment a separate output path if you want to keep both exports.

Use **YAML** to review changes. **Save** (Ctrl+S or Cmd+S) updates the open file after confirmation. Studio checks whether the file changed on disk first. **Save as** creates a separate file. Validation, previews and draft runs leave the original YAML untouched.

The CLI also reads YAML from standard input with `--config -`. Relative paths then start in the current directory.

### Preview a stage

Select a filter or deduplication step. Under **Stage preview**, choose a saved run and the stage that produced your input. Change a setting to see which examples the step would keep or drop. **Changed** shows records that switch groups. The length filter charts instructions and responses separately. Other previews show rejection reasons. Expand a record for details.

Studio tests the first 500 saved rows at most. It reruns only the selected step in a temporary folder. Upstream edits have no effect until you run the pipeline again. When a version 2 plan matches the stage ID, type and preceding stage ID, Studio compares both sets of settings on the same rows. Otherwise it compares against the unfiltered input.

Previews support length, canary, repetition, sentence variance, heuristic language detection and exact and near deduplication. Near deduplication previews allow up to 1,024 hashes and 1,024 bands. No preview calls a model provider.

Studio listens on loopback. Keep the printed link private. Anyone with the link and local access can read project data and run configs with your account's permissions. Use trusted configs only. Runs can write outside the project and call paid providers. Use `--no-open` to print the link without opening a browser.

### Try the agent prototype offline

Download [arka-agent.html](docs/prototypes/arka-agent.html) and open it in a browser. This standalone demo simulates chats and runs with sample data. It runs separately from `arka view`, makes no model calls and resets when you reload the page.

1. Choose **New thread** and send `Set length to 24`.
2. Open **YAML** to check `min_response_chars`, then send `/inspect` to see which replies the filter drops.
3. Send `/trial` and switch threads. Each thread keeps its own draft while the simulated runs continue.

## How It Works

```mermaid
flowchart LR
    A[Seeds<br>JSONL · CSV · PDF] --> B[Normalize] --> C[Generate<br>Prompt · Evol-Instruct]
    C --> D[Dedup<br>Exact · LSH]
    D --> E[Filter<br>Length · Lang · IFD · Judge<br>Canary · Similarity]
    E --> F[Output<br>JSONL · ChatML · Alpaca]
    C -.->|checkpoint| G[(SQLite)]
    D -.->|checkpoint| G
    E -.->|checkpoint| G
```

- **Multi-source ingestion** — JSONL, CSV, or chunked PDF with configurable overlap
- **Two generation strategies** — prompt-based or multi-round Evol-Instruct with operator selection
- **O(n) near-dedup** — MinHash + LSH band bucketing, not brute-force
- **[PII protection](docs/pii.md)** supports local GLiNER2 redaction before storage and later model calls, alongside canary and similarity filters.
- **Resumable runs** — SQLite checkpoints; every stage writes `data.parquet`, `dropped.parquet`, and `stats.json`

## Example Config

```yaml
version: "1"
llm:
  provider: openai
  model: google/gemini-3.1-flash-lite-preview
  api_key: ${OPENROUTER_API_KEY}
  base_url: https://openrouter.ai/api/v1

pipeline:
  - type: seed_source
    path: ./seeds.jsonl

  - type: normalize_conversation

  - type: prompt_based_generator
    target_count: 100
    generation_multiplier: 2

  - type: near
    lsh_bands: 16

  - type: canary
    phrases: ["SECRET_TOKEN"]

output:
  format: chatml
  path: ./output/dataset.jsonl
```

## Documentation

- **[Features & Architecture](docs/features.md)** — pipeline stages, dedup strategies, filter stack
- [Repair failed answers](docs/quality-repair.md) explains bounded answer repair, eligibility and resume.
- [Distilled quality scoring](docs/distilled-quality.md) explains separate training, reusable predictions and cost evaluation.
- [Source audits](docs/source-audits.md) explains deterministic samples, source evidence and observed failure rates.
- **[Configuration Reference](docs/configuration.md)** — every YAML key explained
- **[Example Configs](examples/README.md)** — runnable examples for generation, privacy, scoring, repair, and source audits

## Development

```bash
just check   # ruff lint + format check + pytest
just test    # pytest only
```

## License

MIT
