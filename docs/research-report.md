# Reliable RAG Evaluation Framework

## Abstract

This prototype evaluates whether dense retrieval, rank fusion, and a cross-encoder improve retrieval and extractive answers on a small enterprise-policy corpus. The experiment compares lexical BM25, a sentence-transformer dense retriever, reciprocal-rank hybrid fusion, and a cross-encoder reranking the hybrid candidates. Dense retrieval achieved the best average NDCG@3 on this dataset. Cross-encoder reranking improved the hybrid NDCG@3 from 0.9491 to 0.9959. The results describe 20 synthetic questions and should be treated as a pipeline demonstration rather than evidence about enterprise RAG performance in general.

## Research question

On a fixed labeled corpus, how do lexical retrieval, dense retrieval, hybrid rank fusion, and cross-encoder reranking compare on top-K retrieval quality? Do changes in retrieval rankings also change a deterministic answer-quality proxy?

## Method

The dataset contains 22 fictional enterprise policy passages and 20 questions with graded relevance judgments and reference answers. Each question has one primary passage graded 3. Two questions also have a supporting passage graded 1. All files and per-question results are in the repository.

The experiment used K=3, a candidate pool of 10, and RRF constant 60. Lexical retrieval uses BM25. Dense retrieval uses the 384-dimensional `sentence-transformers/all-MiniLM-L6-v2` model. Hybrid mode fuses lexical and dense rankings. The hybrid+cross variant applies `cross-encoder/ms-marco-MiniLM-L-6-v2` to the fused top 10, then returns three passages. Both public models were loaded at immutable revisions. Recorded libraries were sentence-transformers 5.7.0, Transformers 5.27.1, and PyTorch 2.16.0. Each question was run once with deterministic inference.

For every variant, the answerer extracts one question-overlapping sentence from the returned passages. It does not call a generative language model. Answer relevance is token F1 against the reference. Groundedness checks exact normalized sentence containment in retrieved contexts. As a result, perfect groundedness is expected for this extractive answerer and does not measure the faithfulness of a generative system.

## Results

Means across all 20 questions are shown below. Retrieval metrics use K=3. `results/offline.json` records the feature-hashed baseline. `results/transformer.json` records the pinned model run with sentence embeddings and cross-encoder weights. The table uses the latter run, so its lexical row is included as a common comparison.

| Variant | Recall@3 | Precision@3 | MRR@3 | NDCG@3 | Answer relevance F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 lexical | 0.9250 | 0.3500 | 0.9000 | 0.9090 | 0.6266 |
| Sentence-transformer dense | 1.0000 | 0.3833 | 1.0000 | 1.0000 | 0.6652 |
| Hybrid RRF | 0.9500 | 0.3667 | 0.9500 | 0.9491 | 0.6576 |
| Hybrid plus cross-encoder | 0.9750 | 0.3667 | 1.0000 | 0.9959 | 0.6576 |

On this sample, dense retrieval exceeded lexical NDCG@3 by 0.0910. Cross-encoder reranking increased hybrid NDCG@3 by 0.0468 and recall@3 by 0.0250. Reranking left answer relevance unchanged at four decimal places because the extractive answer selected the same sentence in the two variants. All variants had 100% answer coverage and 100% exact-match groundedness. Those answer scores mainly reflect the generator design and must not be read as a hallucination-rate estimate for a language model.

The offline hash baseline showed a different ordering. BM25 reached NDCG@3 0.9090, hash-dense retrieval 0.6629, hybrid 0.8260, and hybrid plus the overlap comparator 0.9090. The overlap comparator is not a trained reranker. That run is an inexpensive fully offline check, not a substitute for the pinned transformer experiment.

## Discussion

The dense model matches the narrow question and passage wording well in this constructed corpus. Hybrid fusion retains strong performance, while cross-encoder reranking places nearly all judged relevant passages at the top of its candidate lists. These observations support testing a staged retrieve-and-rerank pipeline on broader data. They do not show that dense or hybrid retrieval will outperform lexical retrieval in other domains.

The evidence also shows why retrieval metrics and answer metrics should be reported separately. Answer relevance changed less than rank quality, and exact-match groundedness remained constant. Retrieval improvements do not automatically establish better generated answers.

## Limitations

- The corpus and labels are synthetic, small, and authored together. Query wording often overlaps directly with a passage.
- There is no independent annotator agreement, held-out set, statistical significance test, or sampling from real enterprise queries.
- The answerer is extractive. No experiment here measures an LLM's semantic faithfulness, hallucination rate, or resistance to unsupported claims.
- The exact-match groundedness proxy penalizes valid paraphrases and can accept text that is copied but irrelevant or false.
- One candidate count and one K are reported. No latency, hardware-normalized throughput, model cost, memory use, or latency trade-off is measured.
- PostgreSQL full-text search uses `ts_rank_cd`, whereas the offline lexical baseline uses BM25. Their behavior is not identical. The saved transformer run uses the memory backend.
- Only one dense model, one cross-encoder, one synthetic policy domain, and one dataset split are included.

## Conclusion and next study

In this reproducible synthetic experiment, transformer dense retrieval and hybrid-plus-cross-encoder reranking rank relevant policy passages highly. The study is useful as an implementation and evaluation demonstration. A stronger follow-up should collect independently labeled enterprise queries, include difficult and unanswerable questions, compare multiple domains and K values, measure per-stage latency and cost, and evaluate generated answers with human groundedness judgments. Semantic entailment scores should be calibrated against those judgments before interpreting them as hallucination measurements.

## Sources

- Cormack, Clarke, and Büttcher, [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf), SIGIR 2009.
- Sentence Transformers, [Retrieve and rerank](https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html).
- Es et al., [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217), 2023.
