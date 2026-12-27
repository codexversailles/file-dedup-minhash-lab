# file-dedup-minhash-lab

A fast, zero-LLM text and file deduplication lab built with pure Python and `datasketch==2.1.0`.

## Purpose

When you run deduplication on real documents, two naive mistakes happen constantly:

1. **Missing real duplicates** — slight formatting changes, Unicode quirks, small edits, or a short document pasted inside a longer one slip past exact hashes and plain Jaccard thresholds.
2. **Merging documents that aren't duplicates** — two completely different invoices, support tickets, or contract clauses built from the same template can share 60–79% of their wording and get falsely collapsed into one.

The purpose of this repo is to catch **exact copies**, **edited drafts**, **partial overlaps**, and **template siblings** deterministically in Python—without burning LLM calls on easy comparisons—and to measure the tradeoffs honestly against labeled ground truth.

## What It Does

The pipeline runs four lightweight stages in order:

1. **Exact & Canonical Hashing (`normalize.py`)**  
   Computes a raw SHA-256 hash (catches byte-identical copies) and a normalized SHA-256 hash after NFKC normalization, case folding, punctuation removal, and whitespace collapsing (catches formatting and Unicode variants in O(N) time).
2. **Near-Duplicate Detection (`shingle.py`, `minhash.py`)**  
   Splits normalized text into char 5-grams and word 3-grams, then finds candidates using both a pure-Python affine `PureMinHash` + banded `PureMinHashLSH` and `datasketch==2.1.0` `MinHashLSH`.
3. **Partial Overlap / Containment (`minhash.py`)**  
   Uses `datasketch==2.1.0` `MinHashLSHEnsemble` to answer *"is A mostly inside B?"* (asymmetric containment), catching truncated records and text merged into longer documents even when Jaccard similarity looks low.
4. **Template-Sibling Guard & Clustering (`cluster.py`)**  
   Before case folding, extracts **fact anchors** (numbers, alphanumeric IDs/serials, and mid-sentence proper nouns). If two documents share a lot of boilerplate wording but their fact anchors and word 3-grams diverge, the pair is flagged as a `template_sibling` and blocked from merging in Union-Find.

## Dataset

Evaluated on [`JimmyParker-Verycore/near-duplicate-text-benchmark`](https://huggingface.co/datasets/JimmyParker-Verycore/near-duplicate-text-benchmark) (CC BY 4.0, synthetic, English):

- **`pairs.jsonl`** — 3,500 labeled pairs across 11 transformations (`exact_copy`, `format_only`, `unicode_only`, `boilerplate_added`, `light_edit`, `sentence_reorder`, `truncated`, `merged_into_longer`, `heavy_rewrite`, `template_sibling`, `unrelated`) with exact precomputed Jaccard and containment scores.
- **`collections` (`collection_a.jsonl`, `collection_b.jsonl`, `collection_b_truth.jsonl`)** — 2,000 reference documents in A and 1,500 query documents in B (550 planted from A + 950 new) for end-to-end dataset overlap testing.

Unit tests run 100% offline using the stratified fixture in `contracts/test_pairs_fixture.json`. The full JSONL files are downloaded into `.cache/hf_benchmark/` on first evaluation run.

## Benchmark Results

Measured with default rules (`contracts/dedup_rules.json`):

| Evaluation | Precision | Recall | F1 | Key Detail |
| :--- | ---: | ---: | ---: | :--- |
| **`pairs.jsonl` (3,500 pairs)** | 0.9517 | 0.9965 | 0.9736 | Template-sibling FP rate: **0.80%** (4/500); Partial-overlap recall: **100%** (500/500) |
| **`collection_b` in `collection_a` (1,500 × 2,000)** | 0.9447 | 0.9945 | 0.9690 | 547/550 planted caught; **99.27%** exact source recovery; **50/50** truncated caught; 889 new template siblings blocked |

*Known limit:* Because the pipeline is purely surface-level, `heavy_rewrite` pairs with high char 5-gram overlap (57/300) are still flagged as `near_duplicate`—those borderline cases are the right subset to escalate to embeddings or an LLM if needed.

## Charts

### Threshold Sweep: F1 vs. Template-Sibling False Positives
![Threshold Sweep: F1 vs Template Sibling False Positive Rate](docs/charts/threshold_sweep.svg)

### Jaccard Similarity vs. Max Directional Containment (3,500 Pairs)
![Char 5-gram Jaccard vs Max Directional Containment](docs/charts/jaccard_vs_containment.svg)

### Predicted Classification Across All 11 Transformations
![Classification Breakdown by Benchmark Transformation](docs/charts/transformation_breakdown.svg)

## Project Layout

```text
file-dedup-minhash-lab/
├── src/dedup_lab/
│   ├── normalize.py      # NFKC canonicalization, raw/canonical SHA-256, fact-anchor extraction
│   ├── shingle.py        # char 5-gram & word 3-gram shingles, exact Jaccard & containment
│   ├── minhash.py        # Pure-Python affine MinHash + LSH & datasketch 2.1.0 LSH / LSHEnsemble
│   ├── cluster.py        # Union-Find, 5-way pair classifier, template guard, pipeline
│   └── cli.py            # Typer + Rich CLI (compare, cluster, overlap, sweep)
├── eval/
│   ├── metrics.py        # P/R/F1, template-sibling FP rate, partial-overlap recall, collection audit
│   └── sweep_thresholds.py
├── contracts/
│   ├── dedup_rules.json        # Tunable thresholds & clustering policy
│   └── test_pairs_fixture.json # Offline 22-pair stratified contract fixture
├── notebooks/
│   └── 01_jaccard_vs_containment.ipynb
└── tests/
```

## Setup & Usage

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

### Run tests (offline)

```powershell
pytest -v
```

### Compare two texts or files

```powershell
dedup-lab compare "Invoice 1042 for Northwind Logistics." "invoice 1042 for northwind logistics"
```

### Cluster duplicates in a folder or `.jsonl` corpus

```powershell
dedup-lab cluster .cache\hf_benchmark\collection_b.jsonl --backend datasketch
```

Useful flags: `--backend pure`, `--include-partial`, `--no-template-guard`, `--output-json clusters.json`.

### Measure dataset overlap (B in A)

```powershell
dedup-lab overlap .cache\hf_benchmark\collection_a.jsonl .cache\hf_benchmark\collection_b.jsonl
```

### Run the full benchmark sweep & generate Plotly charts

```powershell
dedup-lab sweep --out-dir eval_outputs
```

Outputs `eval_report.json`, `threshold_sweep.html`, and `jaccard_vs_containment.html` inside `eval_outputs/`.
