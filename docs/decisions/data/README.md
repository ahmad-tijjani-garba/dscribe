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
