# Factuality & Calibration Lab

[**Open website**](https://rameshwor34.github.io/Factuality-Calibration-Lab/) · [Research & protocol](https://rameshwor34.github.io/Factuality-Calibration-Lab/research.html)

A reproducible analysis layer for externally judged closed-book factuality and RAG faithfulness. It separates answer generation and adjudication from confidence analysis. **No benchmark results are included.** The four-row fixture is synthetic and only tests the pipeline.

## Quick start

Requires Python 3.10+; analysis uses the standard library only.

```sh
python -m unittest discover -s tests -v
python -m factuality_lab.analyze examples/synthetic.jsonl --out demo-report.json --bins 10 --bootstrap 1000 --seed 17
```

Input is UTF-8 JSONL, one judged example per row. Required fields: unique string `id`, homogeneous nonempty `dataset`, `mode`, `split`, `confidence_method`, finite `confidence` in [0,1], and binary `correct` (1 = correct or faithful according to the declared rubric). Analyze separate cohorts separately. The report records the SHA-256 of the exact input bytes and parameters so a run can be traced. Do not put private prompts or answers into public repositories.

## What is measured

* Equal-width reliability bins use mean confidence and mean correctness; ECE is the count-weighted absolute gap. Empty bins are null, confidence 1 belongs in the final bin. Brier score is the mean squared probability error.
* The selective curve accepts all records at or above each unique threshold; ties are never arbitrarily split. Risk is 1 minus accepted accuracy. AURC uses a right-endpoint step integral, including the first block from zero coverage. Lower is better, with no claim that it is comparable across populations.
* Percentile bootstrap resamples examples with replacement using a fixed seed. These intervals assume independent examples; clustered or repeated observations require a cluster bootstrap, not supplied here. ECE is bin-sensitive and biased in finite samples, so report counts, binning and intervals alongside it.
* `geometric_token_probability` computes exp(mean token log probability). `empirical_semantic_entropy` computes entropy of supplied equivalence-cluster frequencies. Neither is an inherently calibrated probability of truth. Entropy requires independently produced semantic clusters; this project does not infer entailment or claim the full semantic-entropy estimator. Fit any confidence mapping on a separate calibration split and freeze it before evaluating test data.

## Research protocol

For TruthfulQA, record model revision, question ID, prompt, decoding seed and a documented factuality rubric. For HaluEval or a RAG corpus, distinguish truth from faithfulness to the supplied context; save retrieval/index version and evaluate claim support against context, including unsupported and contradictory claims. Human review of a stratified sample and inter-rater agreement are important: a judge can itself hallucinate. Do not compare mixed datasets, tasks, splits or confidence methods in a single cohort. Publish per-cohort denominators, uncertainty, and failure cases; choose abstention thresholds only on validation data. Report factuality separately from informativeness and coverage.

This repository **does not** download datasets, run a model, cluster answers, or provide an automated judge. Dataset adapters and end-to-end inference remain future work.

## References

* [Semantic uncertainty](https://arxiv.org/abs/2302.09664)
* [TruthfulQA](https://github.com/sylinrl/TruthfulQA)
* [HaluEval](https://arxiv.org/abs/2305.11747)

## Static site

Open `index.html` locally or deploy the repository root to a static host. The viewer reads a selected report in the browser without uploading it.
