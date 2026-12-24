# Experiment protocol

## Dataset

`data/documents.json` contains 22 fictional policy passages. `data/cases.json` contains 20 questions, reference answers, and graded document relevance judgments. Grade 3 denotes a primary answer passage and grade 1 denotes supporting context. Documents and questions were authored together for this prototype, with no independent annotation.

## Runs

Run `python -m raglab.experiment --k 3 --candidates 10 --reranker overlap --output results/offline.json` after installation. The default backend uses BM25 and signed feature hashing over word unigrams and bigrams. The runner compares lexical, dense, hybrid, and hybrid with the selected reranker. `--reranker none` omits the last variant. Use `--reranker cross` with the models extra and the settings in the README for the transformer run.

The pinned transformer weights can be cached locally by setting `RAGLAB_EMBED_MODEL_PATH` and `RAGLAB_CROSS_MODEL_PATH` to directories containing the corresponding model files. Keep `RAGLAB_EMBED_MODEL`, `RAGLAB_CROSS_MODEL`, and their revision values set to the recorded public model IDs and immutable revisions.

The runner writes per-question rankings, answers, metrics, aggregate means, configuration, and a canonical dataset SHA-256. It excludes wall-clock timings. Set the model revision variables to immutable model commits for repeatable transformer downloads. Hardware and library versions may still cause small numerical differences.

For PostgreSQL experiments, initialize and seed a fresh database with the same corpus, set `RAGLAB_BACKEND=postgres`, and run the same command. Keep the database free of additional documents for a comparable experiment. Database lexical ranking uses PostgreSQL full-text search and differs from in-memory BM25.

## Metrics

| Metric | Definition |
| --- | --- |
| Recall at K | Number of relevant documents in the first K divided by the number of judged relevant documents |
| Precision at K | Number of relevant documents in the first K divided by K |
| MRR at K | Reciprocal rank of the first relevant document in the first K, or zero |
| NDCG at K | Discounted gain using `2^grade - 1`, divided by the ideal discounted gain |
| Answer relevance F1 | Token overlap F1 between the extracted answer and reference answer |
| Groundedness | Fraction of answer sentences whose normalized tokens occur contiguously in a retrieved passage |
| Unsupported rate | One minus groundedness for nonempty answers |
| Hallucination proxy | The unsupported rate, used as a conservative signal rather than a factuality judgment |
| Answer coverage | Fraction of questions with a nonempty answer |

Groundedness and unsupported rate are undefined for empty answers and excluded from their means. The coverage metric makes abstention visible. Unsupported text can be a valid paraphrase, and copied text can be wrong or irrelevant. These proxies do not measure semantic entailment or factual truth. The extractive answerer makes perfect exact-match groundedness largely expected.

## Interpretation

Compare variants on the same questions and K. Examine per-question results alongside averages. No significance test or independent holdout is included. The small synthetic corpus is suitable for checking the pipeline and forming hypotheses. A production study needs independent judgments, harder queries, realistic generation, and cost and latency measurements.
