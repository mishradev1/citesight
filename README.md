# CiteSight

Visually-grounded document intelligence: ask natural-language questions over real
SEC filings (and, later, arXiv papers) and get answers that cite the exact page the
evidence came from. Built to demonstrate production AI-engineering patterns — RAG, a
LangGraph multi-agent graph with a self-correcting verifier, an eval harness, and an
LLMOps-ready shape — not an API wrapper.

This repo ships a **runnable baseline** (real EDGAR ingestion → BM25 retrieval →
plan/retrieve/synthesize/verify graph → tested eval harness → FastAPI). The
distinctive parts — late-interaction **visual retrieval (ColPali)** and a vector DB —
are wired as clearly marked interfaces so you can build up to them without a GPU.

## Architecture

```
SEC EDGAR / arXiv                       (data sources)
      │
      ▼   offline: parse → paginate → index
  BM25 text index  ── upgrade → + ColPali visual index (Qdrant multi-vector)
      │
      ▼   online: LangGraph state machine
  plan → retrieve → synthesize (Claude) → verify ──grounded?──► answer + page citations
             ▲______________________________________│  no → re-retrieve (wider k)

  cross-cutting: eval harness (recall@k, MRR, nDCG, A/B) · LLMOps (traces, cost, cache)
```

## Quickstart (Windows PowerShell)

```powershell
py -3.12 -m venv .venv            # 3.12 recommended; some ML wheels lag on 3.14
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

Copy-Item .env.example .env       # then edit CITESIGHT_SEC_USER_AGENT (SEC requires it)

python scripts\ingest_filings.py --ticker AAPL --form 10-K --limit 1
python scripts\run_eval.py
uvicorn citesight.api.main:app --reload
```

Then:

```powershell
curl.exe -X POST localhost:8000/query -H "content-type: application/json" `
  -d '{"question":"What were total net sales?"}'
```

The baseline runs with **no API key** (stub synthesis). For real answers with inline
`[doc_id p.N]` citations, set `CITESIGHT_GOOGLE_API_KEY` in `.env` — a **free** Gemini
key from [Google AI Studio](https://aistudio.google.com/apikey). The LLM layer is
pluggable (`llm.py`); Anthropic is also supported via `CITESIGHT_LLM_PROVIDER=anthropic`.

Run the tests:

```powershell
pytest -q
```

## Project layout

```
src/citesight/
  config.py            settings (pydantic-settings)
  ingestion/           EDGAR client, HTML/PDF parsing, ingest pipeline
  indexing/            PageRecord + BM25 index; embedding interfaces (dense/visual)
  retrieval/           HybridRetriever facade + RRF fusion
  agents/              LangGraph state, nodes, compiled graph
  evaluation/          ranking metrics, golden-set loader, eval harness (A/B)
  api/                 FastAPI app (/health, /ingest, /query)
scripts/               ingest_filings.py, run_eval.py
evals/                 golden_set.sample.jsonl
tests/                 metrics, EDGAR URL building, HTML parsing
```

## Upgrade path (turns the baseline into the portfolio piece)

Each item below is stubbed behind an interface so nothing upstream changes:

1. **Visual retrieval (the differentiator) — implemented.** ColPali/ColQwen2 embeds
   rendered page images (`indexing/embeddings.ColPaliEmbedder`), stored as Qdrant
   multi-vectors with the MAX_SIM comparator (`indexing/visual_store.QdrantVisualStore`)
   and fused with BM25 via RRF (`retrieval/hybrid.py`). A pure-numpy `InMemoryVisualIndex`
   is available for tests/small demos. Enable it (needs a GPU — or run on Modal / HF
   Endpoints — plus a running Qdrant):

   ```powershell
   pip install -e ".[ml,stores]"
   docker compose up -d
   python scripts\ingest_filings.py --ticker AAPL --render   # render page images (PDF sources)
   python scripts\build_visual_index.py                      # ColPali embed -> Qdrant
   $env:CITESIGHT_ENABLE_VISUAL = "true"; uvicorn citesight.api.main:app --reload
   ```

   HTML filings (most 10-Ks) are rendered to page images via headless Chromium — install
   the render extra (`pip install -e ".[render]" && playwright install chromium`) and
   ingest with `--render`. PDF sources (and arXiv papers) render without a browser.
2. **The A/B table.** `evaluation/harness.compare_ab` already runs multiple systems over
   the same queries — add the ColPali retriever and publish "visual vs. text RAG."
3. **LLM-judge verifier — implemented.** `agents/nodes.verify` scores answer
   groundedness with an `LLMJudge` (`evaluation/judge.py`) using the `judge_model`
   (Gemini by default); a low score drives the graph's self-correct retry. Falls back to
   accepting when no LLM key is set, so the offline baseline still runs.
4. **LLMOps.** Add Langfuse tracing around graph nodes, a per-query cost/latency
   dashboard, a semantic cache, and model routing (cheap default model + a stronger
   model for hard queries).
5. **Eval gate in CI.** Extend `.github/workflows/ci.yml` to run `run_eval.py` and fail
   on metric regressions.

`docker compose up -d` starts Qdrant + Postgres/pgvector for steps 1 and 4.

## Notes

- SEC requires a descriptive `User-Agent` ("Name email"); requests without one are
  rejected. Set `CITESIGHT_SEC_USER_AGENT` in `.env`.
- LLM provider defaults to Gemini (`gemini-2.5-flash`, free tier) through a pluggable
  layer (`llm.py`); switch to Anthropic with `CITESIGHT_LLM_PROVIDER=anthropic`.
