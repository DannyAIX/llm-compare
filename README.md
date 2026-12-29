# llm-compare

**Live demo:** https://llm-compare-danny.streamlit.app (password on request)

Ask the same question to multiple LLMs, have an AI judge score each answer, and get a final answer that combines the best of all of them.

## Why

There is no "best LLM" in general — only the best one for a specific question. This tool makes that comparison automatic: speed, factual accuracy, completeness and clarity, side by side.

## How it works

```mermaid
flowchart LR
    Q[Question] --> G[Gemini]
    Q --> O[GPT-OSS 120B]
    Q --> W[Qwen 3.8]
    G & O & W --> A[Anonymize + shuffle]
    A --> J[Judge: structured scores]
    J --> S[Synthesizer]
    S --> F[Final answer]
```

1. **Ask** — the same question goes to models from Google, OpenAI (open-weights) and Alibaba, timing each one.
2. **Judge** — an LLM scores every answer (accuracy, completeness, clarity, 1–10) using structured output (Pydantic + function calling) and flags factual errors.
3. **Synthesize** — a final answer merges the correct points from all models and drops what the judge flagged as wrong (Mixture-of-Agents pattern).

## Bias mitigation

LLM-as-a-judge has known biases. This project addresses them explicitly:

| Bias | Mitigation |
|---|---|
| Self-preference (judge favors its own family) | Answers are anonymized as A, B, C |
| Position (favors the first answer) | Order is shuffled on every run |
| Verbosity (favors longer answers) | Prompt penalizes errors over style and does not reward length |
| Hallucination in the final answer | Synthesizer may only use facts present in the answers |

## Example

```text
$ uv run llm-compare "¿Qué es lo mejor para quemar grasa?"

=== Gemini Flash Lite (Google) (3.2s) ===
...
=== GPT-OSS 120B (OpenAI vía Groq) (5.2s) ===
...
=== Qwen 3.8 27B (Alibaba vía Groq) (0.1s) ===
ERROR: 429 rate_limit_exceeded   <- one provider fails, the run continues

=== VEREDICTO DEL JUEZ ===
GPT-OSS 120B (OpenAI vía Groq): precisión 9 | completitud 9 | claridad 9 | total 27/30
Gemini Flash Lite (Google):     precisión 9 | completitud 9 | claridad 8 | total 26/30

=== RESPUESTA FINAL (lo mejor de cada modelo) ===
Combines GPT-OSS's structure (protein per kg, progress tracking) with points
only Gemini mentioned (8,000–10,000 daily steps, fiber, caffeine evidence),
in a fraction of the winner's length.
```

## Limitations (and what I learned)

When asked about Guatemalan cooperative regulation, all three models, the judge and the synthesizer confidently repeated the same factual errors (wrong law number, a regulator that doesn't exist). A judge can only check facts against its own knowledge. **Comparing models doesn't fix shared blind spots — grounding does.** That's the motivation for my next project: a RAG assistant that answers from verified sources.

Judge and synthesizer run on different providers, and output length is capped for some models, to stay within free-tier rate limits (tokens per minute).

## Tech stack

- Python 3.12, [uv](https://docs.astral.sh/uv/), [ruff](https://docs.astral.sh/ruff/)
- LangChain (LCEL, structured output)
- Gemini API, Groq (GPT-OSS, Qwen)
- Pydantic

## Getting started

```bash
git clone https://github.com/DannyAIX/llm-compare.git
cd llm-compare
cp .env.example .env   # add your GOOGLE_API_KEY and GROQ_API_KEY (both have free tiers)
uv sync
uv run llm-compare "Your question here"
```

On GitHub Codespaces, add the keys as Codespaces secrets instead of using `.env`.

## Project structure

```text
src/llm_compare/
├── providers.py    # models to compare, judge and synthesizer
├── compare.py      # asks all models, measures latency, isolates failures
├── judge.py        # anonymized scoring with structured output
├── synthesizer.py  # merges the best of every answer
└── __init__.py     # CLI entry point
```

## Roadmap

- [x] Web UI (Streamlit)
- [ ] Parallel model calls
- [ ] Cost per answer
- [ ] Batch evaluation over a question set

## Author

**Danny Palacios** — Oracle DBA turned AI builder. MBA (INCAE).
[DEORUMx](https://deorum.pro) · [LinkedIn](https://www.linkedin.com/in/palaciosdanny)