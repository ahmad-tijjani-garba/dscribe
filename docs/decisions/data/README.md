# Data behind decision 0001 (read 2026-11-26)

- `openrouter_vlm_snapshot_2026-11-26.csv`: one row per candidate model. Speed and latency come from the
  OpenRouter model pages (per-provider P50 figures shown that day). Prices come from the endpoints API.
  MMMU-Pro comes from the Artificial Analysis figures shown on OpenRouter.
- `openrouter_endpoints_2026-11-26.csv`: every provider endpoint from
  `https://openrouter.ai/api/v1/models/<id>/endpoints`, with price, quantisation, context, uptime and
  JSON-output support. The API returned no throughput or latency.
- Licence and size of Qwen3.8-27B come from the Hugging Face model card (`Qwen/Qwen3.8-27B`): apache-2.0,
  27,781,427,952 parameters in BF16.

These numbers change daily; they record what the decision was based on, not current prices.

# Data behind decision 0003 (runs of 2026-11-26/27)

- `sintel_runs_2026-11-26/`: the output (`dscribe.ad/v1` JSON) of every real Replicate prediction on the Sintel
  trailer (Blender Foundation, CC BY 3.0), numbered 01-19 in the order they were run. Each file's `meta` has the
  model, thinking setting, check counts, stage times and cost.
- `sintel_runs_2026-11-26.csv`: one row per run: model, thinking, dscribe build, lines read, Thai misspellings
  and on-screen text read (from reading every Thai line; no native reviewer yet), the main issue, model and total
  seconds, and cost.
