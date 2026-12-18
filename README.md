# Maildesk

[![Maildesk CI](https://github.com/nhs102/maildesk-api/actions/workflows/ci.yml/badge.svg)](https://github.com/nhs102/maildesk-api/actions/workflows/ci.yml)
[**Try the demo**](https://maildesk-api.vercel.app/) · [Replay the evaluation](https://maildesk-api.vercel.app/#evaluation) · [Swagger UI](https://maildesk-api.vercel.app/docs)

Maildesk is a FastAPI service that answers questions about U.S. mail using 30 hand-written summaries of 10 public USPS guides. It shows the source, exposes how each passage ranked and declines questions it cannot support.

**How do you tell when retrieval is helping?** On 30 answerable challenge questions, BM25 found the right passage first 16 times. MiniLM and hybrid search each did it 25 times. Reranking the three hybrid candidates with a cross-encoder dropped that to 22. The demo lets you inspect all three candidates and replay the misses.

[![Maildesk answering a vacation hold question with the source, the three ranked passages and an extracted duration](docs/maildesk.png)](https://maildesk-api.vercel.app/)

## Try it in a minute

1. Ask **How long can USPS hold my mail?** Look for the highlighted duration and the [USPS source](https://www.usps.com/manage/hold-mail.htm).
2. Ask **How much does a PO Box cost?** The retrieval scores look strong, but the indexed guides contain no current prices. The API skips generation.
3. Open [Evaluation](https://maildesk-api.vercel.app/#evaluation) and replay a missed case. Compare the expected source with the live decision and expand the API response.

```sh
curl -fsS 'https://maildesk-api.vercel.app/answer?explain=true' \
  -H 'Content-Type: application/json' \
  -d '{"question":"How long can USPS hold my mail?"}'
```

The optional `explain` flag adds the top three passages, score components, individual retriever choices and generation status. The initial request can take a few seconds to load the models. Ask general questions in English and omit personal details. This independent project cannot track parcels or change postal accounts.

## Evaluation

The [development set](evaluation/questions.json) informed passage wording, plural normalization, the lexical weight and the cutoff. The [challenge set](evaluation/challenge.json) adds one question per passage and ten unsupported requests. Both sets are synthetic. The challenge questions were written after [freezing retrieval](https://github.com/nhs102/maildesk-api/commit/874ba7b). Three scope failures prompted [a policy change](https://github.com/nhs102/maildesk-api/commit/b640f12). After seeing the first results, I also changed the precision of the retrieval model and reduced the maximum keyword bonus from 0.15 to 0.05. The current numbers are regression results on these specific questions.

### Finding the right passage

Hit@1 counts the times the first result matched the labeled passage, before applying the decision rules. Hit@3 allows a match in any of the first three. Only answerable questions enter these denominators.

| Retrieval method | Development Hit@1 | Challenge Hit@1 | Challenge Hit@3 |
| --- | ---: | ---: | ---: |
| BM25 | 33/40 (82.5%) | 16/30 (53.3%) | 22/30 (73.3%) |
| MiniLM cosine | 40/40 (100%) | 25/30 (83.3%) | 27/30 (90.0%) |
| **Hybrid, deployed** | **40/40 (100%)** | **25/30 (83.3%)** | **28/30 (93.3%)** |
| Cross-encoder on the top three | 39/40 (97.5%) | 22/30 (73.3%) | 28/30 (93.3%) |

The [offline reranker](evaluation/rerank.py) jointly scored each question and its three hybrid candidates. It fixed one challenge result and introduced four errors, so it stays out of the deployed function. [Inspect every ranking change](evaluation/rerank_results.json).

### Choosing whether to answer

| Deployed hybrid pipeline | Development | Challenge |
| --- | ---: | ---: |
| Correct citations among answers | 39/39 | 24/28 |
| Answered among supported requests | 39/40 | 28/30 |
| Declined among unsupported requests | 10/10 | 10/10 |
| Correct source or correct refusal | 49/50 | 34/40 |

A correct citation requires the labeled passage ID and corresponding URL. A correct refusal requires a null label. These metrics measure source selection and coverage. Assessing how helpful an answer is requires a separate human review.

- **What changed.** The [first challenge run](https://github.com/nhs102/maildesk-api/blob/02bb2f7/evaluation/challenge_results.json) declined 7/10 unsupported requests. The system retrieved related text for box dimensions, replacement keys and a request to place a hold. Expanding scope checks caught all three without changing retrieval.
- **What still fails.** Of the six remaining challenge misses, four selected the wrong passage and two declined a supported request. For example, the API mistook a request to pause all deliveries for 18 days for a question about intercepting one parcel. It also declined a question about forwarding a weekly magazine. The next experiment would ask a clarifying question when two plausible passages cover different intents.
- **Why use hybrid retrieval?** On this small challenge set MiniLM and hybrid search tied on final decisions. Hybrid search put one additional correct passage in the top three, which users can inspect. For the separate smoke test “How do I forward my mail?”, the lexical bonus moved setup instructions above the cancellation guide. This trade-off merits a larger, independently labeled evaluation.
- **Reproducibility.** The [original CI comparison](https://github.com/nhs102/maildesk-api/actions/runs/50384572743) caught a different PO Box citation on Linux and macOS using the quantized encoder. The current index is built with FP32 MiniLM and includes a model checksum. The query about an approved forwarding request also had a different third result. The deployment verifier checks the ordered candidates as well as the selected source.
- **Inspect the evidence.** [Development report](evaluation/results.json) · [Challenge report](evaluation/challenge_results.json) · [Scoring code](evaluation/run.py). The reports also record the vector-only decision for each question with identical scope rules and cosine cutoff.

## How a request works

```mermaid
flowchart LR
  Q[English question] --> A[FastAPI]
  A --> K[BM25]
  A --> V[MiniLM cosine]
  K --> H[Hybrid ranking]
  V --> H
  H --> P{Scope and similarity}
  P -->|Decline| R[Reason and no citation]
  P -->|Accept| T[FLAN-T5 extracts a span]
  T --> G{Verbatim and complete?}
  G -->|Yes| S[Highlighted passage and link]
  G -->|No| F[Full passage and link]
```

- **Retrieval.** [MiniLM](app/models.py) embeds each title and passage into 384 dimensions. The [retriever](app/search.py) adds a normalized BM25 bonus of up to 0.05 to cosine similarity. A high keyword score cannot bypass the raw cosine threshold of 0.47. Ranking scores are uncalibrated.
- **Extractive RAG.** [FLAN-T5](app/models.py) proposes a highlight. [Validation](app/service.py) checks for a unique text match, preserved numbers and sentence boundaries for non-numeric highlights. The response always retains the curated passage when answering. In the saved runs, 7 of 67 answers included an accepted highlight. The other 60 used the passage alone.
- **Storage.** Docker and local development start an ephemeral PostgreSQL database with pgvector. Vercel performs exact cosine search in NumPy over the same bundled vectors. CI compares both sets of scores for all 90 queries to within an absolute tolerance of 0.00001. At 30 passages, an exhaustive scan is inexpensive and deterministic.
- **Deployment.** The FP32 model pushed the original bundle over this project's serverless size limit. Gzip reduced the tokenizer and model files from 188 MB to 158 MB. At startup the loader checks the restored weights against pinned SHA-256 hashes. The CI job exercises this path while Docker uses uncompressed weights.
- **Operations.** `GET /health` performs a vector lookup. `GET /benchmark` returns published cases without invoking either model. The API logs timing and request IDs while omitting prompts. It limits input to 400 characters and concurrency to two inference requests per process. Busy workers return 429. Model failures return 503.

## Run locally

```sh
docker build -t maildesk .
docker run --rm -p 127.0.0.1:8000:8000 maildesk
```

Or use Python 3.12 in a virtual environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python scripts/download_models.py
python -m uvicorn app.main:app --no-access-log
```

Open the [local demo](http://127.0.0.1:8000/) or [API docs](http://127.0.0.1:8000/docs). Set `INDEX_BACKEND=memory` to use the serverless profile. The model download is about 190 MB. No inference API key is required. After editing [the corpus](data/articles.json), run `python -m scripts.build_index` to update the bundled index.

## Reproduce the results

```sh
RUN_INTEGRATION=1 python -m pytest -q
python -m evaluation.run --compare evaluation/results.json
python -m evaluation.run --split challenge --compare evaluation/challenge_results.json
python -m evaluation.rerank
```

The optional final command downloads a separate 23 MB model. The [CI workflow](.github/workflows/ci.yml) runs lint, 30 unit and API tests, two integration tests, both evaluations and a Docker smoke test. It checks metrics and per-question decisions against the saved reports. Latency and model highlights can vary by machine.

To replay both sets on your own running service, run `python -m evaluation.verify_deployment http://127.0.0.1:8000`. This sends 90 sequential POST requests, checks citations and source text and compares the ranked passage IDs, refusal reasons and decisions against the reports.

## Sources and model files

- [USPS guide summaries and links](data/articles.json). This demo includes only public information and synthetic questions. Consult the original guides for current instructions.
- [MiniLM ONNX](https://huggingface.co/Xenova/all-MiniLM-L6-v2) and [FLAN-T5 small ONNX](https://huggingface.co/Xenova/flan-t5-small). [Pinned revisions and SHA-256 checks](scripts/download_models.py).
- [MS MARCO MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) and its [ONNX conversion](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2) for the offline experiment.
