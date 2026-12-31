# Tadanta: build guide

Tadanta reads a bug report and ranks the files most likely to need fixing.

**Core:** fine-tuned retriever and reranker. **Product:** GitHub App. **Layers:** MCP server, then LangGraph agent.

Tags: **[YOU]** write it yourself (interviewers will probe it). **[HELP OK]** boilerplate, fine to get help with.

## 0. Rules

1. Never index code newer than the bug. For each example, search the **parent of the fix commit**.
2. Split train, validation and test by **time**, never randomly.
3. No model work before the BM25 number exists.
4. No agent work before your model beats BM25 and the pretrained model.
5. Never commit data, weights, `.env` or private keys.
6. Log every experiment, including the failed ones.

## 1. Repo setup

Create the repo `tadanta`, then these folders and empty files.

```
tadanta/
  README.md  SCAFFOLD.md  LICENSE  .gitignore  .env.example
  pyproject.toml  Dockerfile
  src/tadanta/
    data/    mine.py  clean.py  split.py
    index/   chunk.py  bm25.py  dense.py
    models/  train_retriever.py  negatives.py  train_reranker.py
    eval/    metrics.py  run.py
    app/     main.py  github.py
    mcp/     server.py
    agent/   graph.py  tools.py
  tests/
  docs/      experiments.md  decisions.md
```

- Put an `__init__.py` in `tadanta/` and each subfolder.
- `.gitignore`: `.env`, `*.pem`, `data/raw/`, `data/processed/`, `checkpoints/`, `.venv/`, `__pycache__/`. Write the data patterns as `/data/`, so that `src/tadanta/data/` is **not** ignored.
- `.env.example`: `GITHUB_TOKEN`, `GITHUB_APP_ID`, `GITHUB_WEBHOOK_SECRET`, `GITHUB_PRIVATE_KEY_PATH`, `LLM_API_KEY`.
- Dependencies, added when you reach them: `httpx`, `bm25s`, `pytest`; then `tree-sitter`, `tree-sitter-python`, `sentence-transformers`, `datasets`, `numpy`; then `fastapi`, `uvicorn`, `mcp`, `langgraph`. Pin versions once installed.

## 2. Data

Start with **one Python repo** that has 1,000+ closed bug issues and uses "Fixes #123" (check pytest or scikit-learn). Add 3-4 more later and keep one entirely unseen. Leave MariaDB for later: it is C/C++ and tracks bugs in Jira, so it needs a different miner.

### mine.py [YOU]

- Clone the repo. Walk the default branch log for `fix`, `fixes`, `fixed`, `close`, `closes`, `closed`, `resolve`, `resolves`, `resolved` followed by `#N`.
- Also follow merged PRs that close an issue, since many commits only carry the PR number.
- Fetch issue N from the GitHub API. Skip it if the response has a `pull_request` key.
- Handle pagination and rate limits, and cache every response on disk.
- Output one JSON line per pair: `repo, issue_number, title, body, issue_created_at, fix_sha, parent_sha, fixed_files, fixed_at`.
- Use only title and body. Comments often reveal the fix.

### clean.py [YOU]

Drop a pair if:
- no source file remains after removing tests, docs, lockfiles and generated files;
- it touches more than 10 files;
- the body is nearly empty;
- the author is a bot, or it is not a bug (check labels);
- no fixed file exists at `parent_sha`.

Drop new files from the labels. Follow renames. Add a flag for issues whose text already names a fixed file, and report results with and without them.

Read 50 pairs by hand and record how many are wrong in `docs/decisions.md`.

### split.py [YOU]

Sort by `fixed_at`: oldest 70% train, next 15% validation, newest 15% test. Drop train pairs whose issue or fix also appears later. Freeze the test IDs in a file.

## 3. Evaluation (build before any model)

### metrics.py [YOU]

For each issue, using ranked **unique files**:
- **recall@k:** fixed files in the top k / all fixed files.
- **hit@k:** 1 if any fixed file is in the top k, else 0.
- **MRR:** 1 / rank of the first fixed file, 0 if absent.

Average over issues. Report k = 1, 5, 10, 20.

Tests: compute three small cases by hand, including a miss and a multi-file fix.

### run.py [HELP OK]

Input: a ranker name and a split. Output: metrics, time per issue, and a JSON of every ranking. Every ranker has the same interface: `rank(issue_text, repo_path, sha) -> [(file, score)]`.

## 4. BM25 baseline

### bm25.py [YOU]

- Read files at `parent_sha` with `git ls-tree` and `git show`, without checking out.
- One document per file: path plus content.
- Tokenise identifiers: keep the full name and also split `snake_case` and `CamelCase`.
- Cache by blob SHA so unchanged files are processed once.

**Done when:** `run.py` prints recall@5 on validation and it is written in `docs/experiments.md`.

**Then deploy this version** (section 8) before training anything.

## 5. Chunking and pretrained baseline

### chunk.py [YOU]

- With tree-sitter, one chunk per function or method, plus one for the remaining module code.
- Each chunk starts with file path, class name and signature.
- Split chunks that exceed the model's token limit.
- A file that fails to parse falls back to fixed-size windows.

### dense.py [YOU]

- Try `BAAI/bge-small-en-v1.5` and one code-trained embedding model. Keep the better one.
- Follow the model card for query prefixes and normalisation.
- File score = its best chunk score. Start with NumPy dot products.
- Cache embeddings by model name and chunk hash.
- Also try combining BM25 and dense ranks with reciprocal rank fusion.

## 6. Training

Use free Colab or Kaggle GPUs. Save checkpoints outside the session, because sessions end.

### train_retriever.py [YOU]

- Pairs: (issue text, chunk from a fixed file). Prefer the functions the diff actually changed.
- Loss: `MultipleNegativesRankingLoss`, using `SentenceTransformerTrainer`.
- Avoid putting two positives for the same issue in one batch.
- Start: batch 32, learning rate 2e-5, 1-3 epochs. Stop on validation recall@20.

### negatives.py [YOU]

- Take the top BM25 and pretrained results from unfixed files at `parent_sha`.
- Compare random, BM25 and model-mined negatives. This is your main ablation.

### train_reranker.py [YOU]

- Base: `cross-encoder/ms-marco-MiniLM-L6-v2`, using `CrossEncoderTrainer` with binary cross-entropy.
- About 4 hard negatives per positive.
- Rerank the retriever's top 50 chunks, then aggregate to files.

**Done when:** one table on the frozen test set compares BM25, pretrained, fine-tuned, and fine-tuned plus reranker, with the unseen repo separate. Use the test set only for this. Read 30 failures and group them by cause.

If you don't beat the baselines, check labels first, then negatives, then data size.

## 7. Tests to have [YOU]

- No file read for an example comes from after `parent_sha`.
- No test issue appears in train.
- Chunker handles decorators, nested functions and syntax errors.
- Metrics match your hand-worked cases.

## 8. GitHub App

### main.py and github.py [HELP OK]

- Permissions: Issues read and write, Contents read, Metadata read. Subscribe to Issues.
- Handle `issues` with action `opened` only.
- Verify `X-Hub-Signature-256` against the raw body before doing anything.
- Reply within 10 seconds; do ranking in a background task.
- Authenticate with a JWT, then an installation token.
- Ignore bots. Skip duplicate delivery IDs. Never post twice on an issue.
- Comment the top 5 files with links at the indexed commit. Call them suggestions.
- Add `/health`, logging of latency and errors, and a Dockerfile.
- Develop with a tunnel such as smee.io on a test repo. Check current free hosting limits.

**Done when:** opening an issue on your test repo gets a correct-format comment from the hosted app.

## 9. MCP server [YOU]

Use the official `mcp` Python SDK and follow its current quickstart, as its API changes between versions. Start with stdio. All tools are read-only:

- `search_code(issue, k)`: ranked files with scores.
- `read_function(path, name)`: source of one function.
- `git_history(path, limit)`: recent commits.

Reject paths outside the repo. Cap output sizes. Log to stderr, because stdout carries the protocol.

**Done when:** a coding agent can call all three.

## 10. LangGraph agent [YOU]

- State: issue, candidates, evidence, step count, result.
- Flow: retrieve, inspect, decide (inspect more or finish), report.
- Hard limits: 8 tool steps and a token budget.
- Output: suspected function, reason, evidence lines, confidence. Allow "not sure".
- Treat issue text and code as untrusted input. No write or shell tools. Never put secrets in the prompt. Escape `@` mentions in comments.

Compare on the same 50+ test issues: retriever only, agent with grep, agent with your retriever, and one plain LLM call over the top 5 files. Report accuracy, tokens, cost and time.

## 11. README (last)

Problem, demo GIF, results table, architecture, how leakage was prevented, limitations, setup.

## 12. Running it for real

### Indexing [YOU]
- On the `installation` events, clone and index each added repo in the background. Delete its data when it is removed.
- Subscribe to `push`. On the default branch, fetch and re-index only changed blobs, and drop deleted files.
- Store the indexed commit SHA per repo. If an issue arrives before indexing finishes, queue it.
- Persist clones and embeddings on a disk that survives restarts, or rebuild on startup.
- Private repos: fetch with the installation token, never log code, and do not send code to an external LLM without the owner opting in.

### Models and serving
- Publish trained weights with a model card (Hugging Face Hub) and pin the revision the app loads.
- Measure memory and p95 latency on CPU **before** choosing a host. Lower the rerank depth if too slow.
- If the models fail to load, fall back to BM25.

### Reproducibility and CI
- Set `requires-python`, commit a lockfile, fix random seeds.
- Keep each training run's settings, data hash and metrics in `docs/experiments.md`.
- GitHub Actions: run `pytest` and a lint on every pull request.

### Agent LLM
- Pick the provider and a spending cap before week 6. Keep the model name in config, and add its variables to `.env.example`.
- Cap agent runs per repo per day, so that spam issues cannot drain your budget.

## 13. Timeline

| Week | Deliverable |
|---|---|
| 1 | Data, metrics, BM25 number |
| 2 | BM25 app live, chunker, pretrained baseline |
| 3 | Fine-tuned retriever |
| 4 | Reranker, ablations, test table |
| 5 | MCP server |
| 6 | Agent, comparison, README |

**First task:** section 1, then `metrics.py` and its tests.
