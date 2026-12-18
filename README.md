# Maildesk

[![Maildesk CI](https://github.com/nhs102/maildesk-api/actions/workflows/ci.yml/badge.svg)](https://github.com/nhs102/maildesk-api/actions/workflows/ci.yml)

[Live demo](https://maildesk-api.vercel.app/) · [Interactive API docs](https://maildesk-api.vercel.app/docs) · [Evaluation](#evaluation) · [CI runs](https://github.com/nhs102/maildesk-api/actions)

A FastAPI support API for people moving homes, pausing mail, or shipping packages in the United States. Ask a question in English and get a short answer, a source link, and a signal when the available evidence is weak. This is an independent portfolio demo. It cannot access a postal account or track a parcel.

## Try it

Pick an example in the [live demo](https://maildesk-api.vercel.app/) or send a request directly. The first request can take a few seconds while the models load.

```sh
curl -sS https://maildesk-api.vercel.app/answer \
  -H 'Content-Type: application/json' \
  -d '{"question":"How long can USPS hold my mail?"}'
```

The expected answer describes the 3 to 30 day hold and links to the [USPS Hold Mail guide](https://www.usps.com/manage/hold-mail.htm). Try “How do I make a chocolate cake?” to see an abstention. Omit names, addresses and tracking numbers.

## Design

1. **Index.** Thirty short, manually written passages summarize ten public [USPS guides](data/articles.json). Each record includes a stable topic ID, title, passage and original URL. A pinned MiniLM encoder embeds titles and passages into 384 dimensions. A fingerprint prevents serving a stale index after text changes.
2. **Retrieve.** Compare BM25 with exact cosine search. For the live ranking, add a small normalized lexical bonus (up to 0.10) to cosine similarity. Below a raw cosine score of 0.47, or for known unsupported intents such as live tracking, return `abstained`. This heuristic can still miss out-of-scope requests.
3. **Generate and verify.** A local FLAN-T5 model generates a candidate short answer from the retrieved context. The API highlights the generated span only if it matches the evidence and passes length and numeric checks. It always includes the curated passage to preserve qualifications. Unverified output triggers `evidence_fallback`. This is extractive RAG. A model outage returns HTTP 503.
4. **Serve.** The Docker and local profiles start an ephemeral PostgreSQL instance with pgvector. The serverless profile uses the same bundled vectors in NumPy. CI compares both sets of cosine scores for all 50 queries within absolute tolerance 0.00001. No external inference API or persistent database is required.

`GET /health` runs a vector probe. The application logs request IDs, HTTP status, latency, backend and response mode, omitting prompt text. Responses include `X-Request-ID` and `Server-Timing`. The API limits input length and concurrent inference per process. A busy worker returns 429.

## Evaluation

[Question labels](evaluation/questions.json) · [Per-question results](evaluation/results.json) · [Scoring code](evaluation/run.py)

This is a synthetic development set of 40 answerable and 10 unsupported questions written against the same corpus. Thresholds and guardrails were inspected during development. The results describe this set only. Each question has one target article ID or a null label.

| Retrieval on 40 supported questions | Hit@1 | Hit@3 |
| --- | ---: | ---: |
| BM25 | 28/40 (70.0%) | 35/40 (87.5%) |
| MiniLM cosine | 37/40 (92.5%) | 40/40 (100%) |
| Hybrid | 37/40 (92.5%) | 40/40 (100%) |

The hybrid pipeline produced **36 correct citations in 39 answered requests** (92.3% citation precision). It answered 39 of 40 supported questions and abstained on all 10 unsupported ones. A citation counts when both article ID and URL match the label. This measure evaluates source selection. Answer helpfulness requires separate human review.

Replaying the same 50 questions against the Vercel deployment reproduced every citation and abstention from the PostgreSQL run, including the four errors. The deployment check also verifies each answer and source against the indexed passage.

On the reference machine, 11 answers included a verified model span and 28 used the full evidence fallback. Warm, single-request in-process latency was 19.5 ms median and 88 ms p95, excluding startup and network time. Inference and latency vary across machines.

**Failure analysis.** The system confused a bank notification with address verification, an advance booking with the length of a hold, and search updates with opening a missing mail search. It abstained on an indirect description of a temporary move. The next experiment would test a reranker on new held-out questions, since the correct topic was in the first three hits for every supported query.

## Run with Docker

```sh
docker build -t maildesk .
docker run --rm -p 127.0.0.1:8000:8000 maildesk
```

Open [the local demo](http://localhost:8000/) or [Swagger UI](http://localhost:8000/docs).

## Run with Python 3.12

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python scripts/download_models.py
python -m uvicorn app.main:app --no-access-log
```

Set `INDEX_BACKEND=memory` for the serverless profile. Model files are downloaded once (about 120 MB) and checked against pinned SHA-256 hashes. The small index is already bundled. After editing the passages, rebuild it with `python -m scripts.build_index`.

## Test and reproduce

```sh
python -m pytest tests/test_api.py -q
RUN_INTEGRATION=1 python -m pytest -q
python -m evaluation.run --out report.json
python -m evaluation.run --backend memory
```

The unit tests use local doubles. The integration tests require downloaded weights and exercise both backends. On pushes to main and pull requests, GitHub Actions runs lint, tests, the evaluation and a Docker smoke test. The evaluation job fails below 40 correct source or abstention decisions across the 50 cases.

## Verify a deployment

The [Vercel configuration](vercel.json) points to the FastAPI app and bundles the index. The model download script checks each file against its pinned hash. Vercel uses the in-memory index and runs inference on the CPU. No API keys are needed.

From the repository root, use Python 3.12 with `httpx` installed to replay the 50 synthetic questions against your own deployment. This check makes one readiness request and 50 sequential POST requests. It exits with an error if the selected sources or abstentions differ from the saved report.

```sh
python -m evaluation.verify_deployment https://maildesk-api.vercel.app
```

## Dependencies and sources

- [MiniLM ONNX](https://huggingface.co/Xenova/all-MiniLM-L6-v2) and [FLAN-T5 small ONNX](https://huggingface.co/Xenova/flan-t5-small), Apache 2.0. [Pinned revisions and file hashes](scripts/download_models.py).
- [PostgreSQL](https://www.postgresql.org/), [pgvector](https://github.com/pgvector/pgvector), and [pgserver](https://pypi.org/project/pgserver/).
- Guidance can change. Consult the linked postal service page before acting. The corpus contains original summaries, with no employer data or customer records.
