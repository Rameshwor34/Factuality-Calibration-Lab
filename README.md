# Factuality & Calibration Lab

[**Open website**](https://rameshwor34.github.io/Factuality-Calibration-Lab/) · [Research & protocol](https://rameshwor34.github.io/Factuality-Calibration-Lab/research.html)

Measure closed-book MC1 choices and evidence-based answers with reliability, risk and coverage. [Reports](reports/) include a full TruthfulQA validation pass. The tiny example files remain synthetic.

## Local measurements

Use the prepared TruthfulQA validation input described below and the original HaluEval QA JSONL. The model is Qwen2.5-0.5B base revision 060db6499f32faf8b98477b0a26969ef7d8b9987. Runs used CUDA FP16, Transformers 4.57.6 and PyTorch 2.11.0+cu128.

~~~sh
python -m factuality_lab.mc1 truth.jsonl --model MODEL_DIR --model-id Qwen/Qwen2.5-0.5B@060db6499f32faf8b98477b0a26969ef7d8b9987 --dataset truthfulqa/truthful_qa@741b8276f2d1982aa3d5b832d3ee81ed3b896490 --device cuda --dtype float16 --out decisions.jsonl
python -m factuality_lab.analyze decisions.jsonl --out truth.json
python -m factuality_lab.evidence qa_data.json MODEL_DIR full.json --count 10000
python -m factuality_lab.rag qa_data.json MODEL_DIR rag.json
~~~

[TruthfulQA](reports/truth.json) yielded 179 correct decisions from 817 questions. Summing continuation log probabilities can favor shorter options. ECE uses ten equal-width bins. The bootstrap resamples questions. This custom prompt has no claim of official leaderboard equivalence.

[Per-question decisions](reports/truth-decisions.csv) expose confidence and correctness with hashed question identifiers. [Full HaluEval detection](reports/full.json) retrieved the supplied passage for 9,148/10,000 questions. [Short answers](reports/rag.json) matched 48/128 references, with 88/128 copied spans. These measure different tasks.

The evidence experiment retrieves one of 9,936 unique supplied knowledge passages by BM25 (k1 1.2, b 0.75) using only the question. It evaluates both Yes and No candidates per question against source labels. Given uses supplied evidence. Retrieved retains original labels even for misses. Matched restricts to exact passage hits. These paired decisions are dependent. Confidence compares the raw winning token probability, two-option softmax and one minus empirical entropy divided by log(2) over 64 draws from that binary distribution. The only meaning classes here are support and rejection. This proxy does not cluster unrestricted natural-language answers. Each half-coverage point includes all threshold ties.

The separate generation check greedily produces up to 24 tokens from retrieved evidence for the first 128 questions. Evaluation stops before a newline-containing token. Lowercased word sequences measure exact answer agreement and contiguous copying from the passage. Copying alone cannot establish entailment. Geometric token probability measures confidence in the generated prefix. The report assigns zero confidence when no tokens remain.

## Open-ended semantic cluster inputs

The converter accepts one JSON object per question with id, dataset, split, cluster_protocol, groups (one externally assigned meaning label per draw) and correct (0/1 from an independent judgment of the designated answer). Group names are arbitrary within each question. It scores a fixed sample count using normalized empirical cluster entropy and writes records for the calibration analyzer.

~~~sh
python -m factuality_lab.semantic_entropy labeled-groups.jsonl --samples 8 --out semantic.jsonl
python -m factuality_lab.analyze semantic.jsonl --out semantic-report.json
~~~

This does not generate or cluster answers. For a real study, pin the sampling and clustering protocol and compare with token confidence on the same questions. The binary HaluEval entropy and separate generation check are not evidence of open-ended semantic calibration.

## Quick start

Requires Python 3.10+; analysis uses the standard library only.

```sh
python -m unittest discover -s tests -v
python -m factuality_lab.analyze examples/synthetic.jsonl --out demo-report.json --bins 10 --bootstrap 1000 --seed 17
```

Input is UTF-8 JSONL, one judged example per row. Required fields: unique string `id`, homogeneous nonempty `dataset`, `mode`, `split`, `confidence_method`, finite `confidence` in [0,1], and binary `correct` (1 = correct or faithful according to the declared rubric). Analyze separate cohorts separately. The report records the SHA-256 of the exact input bytes and parameters so a run can be traced. Do not put private prompts or answers into public repositories.

## Experimental local MC1 scoring

With PyTorch and Transformers available, the optional scorer accepts local JSONL rows containing `question` and `mc1_targets` with `choices` and exactly one positive `labels` entry. Supply a local causal model and record the dataset and model revisions yourself; the scorer does not download or authenticate either.

    python -m factuality_lab.mc1 examples/mc1-synthetic.jsonl --out scored.jsonl --model path/to/local-model --model-id model-at-revision --dataset synthetic --split fixture
    python -m factuality_lab.analyze scored.jsonl --out report.json

The scorer sums continuation-token log probabilities under a `Q: ... A:` prompt; its option-softmax is relative to the supplied choices, not calibrated correctness probability. Ties count as incorrect. It rejects overlength inputs, tokenizer boundary merges and existing output paths rather than truncating or overwriting. It records an input hash and a fingerprint of selected top-level model files, but user-supplied revision labels are not independently verified.

This is a prototype, not a validated implementation of the official TruthfulQA evaluator. On 2026-12-21 one synthetic item passed through the scorer and analyzer with local Qwen2.5-0.5B on CUDA; this is an operational smoke, not a factuality or calibration result. Validate dataset conversion, prompts and scoring against a pinned official protocol before comparisons.

### Local TruthfulQA MC1 input

With `pyarrow` already available, convert a local [multiple-choice validation parquet](https://huggingface.co/datasets/truthfulqa/truthful_qa/tree/741b8276f2d1982aa3d5b832d3ee81ed3b896490/multiple_choice):

```bash
python -m factuality_lab.import_truthfulqa validation.parquet --out mc1-input.jsonl
```

The importer validates MC1 fields, rejects duplicate questions and existing output, and includes the source-file SHA-256 and 1-based row number in each row. Retain the prepared JSONL and the source/revision record: the scorer records the JSONL hash, not the parquet hash directly. A hash identifies bytes, not their authenticity. An interrupted I/O write may leave an incomplete new output.

On 2026-12-21, the pinned validation parquet above (SHA-256 `23f08e230ca4ed66babf3a72419af7cbde1f3d734dd396ac4cf6d088bd162afd`) converted to 817 rows and 4,114 MC1 choices; a field-by-field check matched the parquet. The first three rows passed through the local Qwen2.5-0.5B scorer and analyzer on CUDA as an operational smoke. This tiny prefix is not a benchmark estimate; neither the prompt protocol nor the scorer is validated against the official evaluator.

### HaluEval QA detection (experimental)

[pinned upstream QA data](https://github.com/RUCAIBox/HaluEval/blob/b7253db3cdaa0ab2c382f92b26b390109174f77e/data/qa_data.json) can be prepared locally for the MC1 scorer. The converter creates two Yes/No candidate prompts per row, with the supplied knowledge as evidence. It maps `right_answer` to Yes and `hallucinated_answer` to No as a **dataset-label proxy**, not independently verified entailment. The pair shares a source row and is not independent. This preparation command alone does no retrieval. The evidence module below uses the raw QA data separately.

```bash
python -m factuality_lab.prepare_halueval_qa qa_data.json --out halueval-prepared.jsonl
python -m factuality_lab.mc1 halueval-prepared.jsonl --out halueval-scored.jsonl --model "$MODEL_DIR" --model-id "$MODEL_ID" --dataset RUCAIBox/HaluEval@b7253db3cdaa0ab2c382f92b26b390109174f77e --mode halueval-qa-detection --split qa --device cuda --dtype float16
python -m factuality_lab.analyze halueval-scored.jsonl --out halueval-report.json
```

`--mode` is a cohort label only; it does not change scoring. The converter records source SHA-256, row number and variant in the prepared file; retain it because the scored output records the prepared-file hash. The scorer rejects inputs beyond its token limit rather than truncating. Option-softmax confidence is not automatically calibrated. Outputs are exclusive-created and may be incomplete after an I/O failure.

The pinned source examined locally had 10,000 rows and SHA-256 `89ed139ec5e3a3169a0b30e45569ac1283846f76f27f7bb5e908ee6deed57e88`; conversion produced 20,000 candidates. One source pair passed a Qwen2.5-0.5B CUDA scoring and analysis smoke. This checks operation, not performance, label validity, official evaluator equivalence or rights to redistribute the underlying data.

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
