# file-dedup-minhash-lab

A fast, zero-LLM text and file deduplication lab built with pure Python and `datasketch==2.1.0`.

## Purpose

When you run deduplication on real documents, two naive mistakes happen constantly:

1. **Missing real duplicates** — slight formatting changes, Unicode quirks, word-level edits, reordered clauses, header/footer wrappers, or a short document pasted inside a longer one slip past exact hashes and plain Jaccard thresholds.
2. **Merging documents that aren't duplicates** — two distinct invoices, support tickets, or contract clauses built from the same template (or an amended contract where `46 business days` changed to `44 business days`) can share 60–95% of their wording and get falsely collapsed into one.

The purpose of this repo is to catch **exact copies**, **edited drafts**, **partial overlaps**, and **template siblings** deterministically in Python—without burning LLM calls on easy comparisons—and to measure the tradeoffs against labeled ground truth.

## What It Does

The pipeline runs four lightweight stages in order:

1. **Exact & Canonical Hashing (`normalize.py`)**  
   Computes a raw SHA-256 hash (catches byte-identical copies) and a normalized SHA-256 hash after NFKC normalization, case folding, punctuation removal, and whitespace collapsing (catches formatting and Unicode variants in $O(N)$ time).
2. **Candidate Retrieval via MinHash LSH & LSH Ensemble (`shingle.py`, `minhash.py`)**  
   Splits normalized text into char 5-grams and word 3-grams, indexing documents with both a pure-Python affine `PureMinHash` + optimal $(b, r)$ `PureMinHashLSH` and `datasketch==2.1.0` (`MinHashLSH` for Jaccard similarity and `MinHashLSHEnsemble` for sub-linear asymmetric containment queries).
3. **Structural Invariants & Word-Count Containment Split (`cluster.py`)**  
   - **Word-multiset reorder detection:** Identical normalized token multisets catch reordered sentences/clauses in $O(|W|)$ time.  
   - **Heaps'-Law-aware length ratio:** Measures length asymmetry on normalized word counts ($\rho_w = \frac{\min(|W_A|, |W_B|)}{\max(|W_A|, |W_B|)}$) rather than deduplicated char 5-gram sets, cleanly separating short header/footer wrappers (`boilerplate_added`, $\rho_w \ge 0.78$) from truncated excerpts and multi-record merges (`partial_overlap`, $\rho_w < 0.78$).
4. **SpotSigs-Style Fact-Anchor Consistency & Union-Find Clustering (`cluster.py`)**  
   Before case folding, extracts **fact anchors** (numbers, dates/times, alphanumeric serials/codes, and mid-sentence proper nouns). High lexical overlap (`char-5 Jaccard >= 0.735` and `word-1 Jaccard >= 0.82`) merges as `near_duplicate` **only when fact anchors are consistent**; any factual conflict (`46 days` vs. `44 days`, different IDs, parties, or locations) blocks Union-Find merging as a `template_sibling`.

## Dataset

Evaluated on [`JimmyParker-Verycore/near-duplicate-text-benchmark`](https://huggingface.co/datasets/JimmyParker-Verycore/near-duplicate-text-benchmark) (CC BY 4.0, synthetic, English):

- **`pairs.jsonl`** — 3,500 labeled pairs across 11 transformations (`exact_copy`, `format_only`, `unicode_only`, `boilerplate_added`, `light_edit`, `sentence_reorder`, `truncated`, `merged_into_longer`, `heavy_rewrite`, `template_sibling`, `unrelated`) with exact precomputed Jaccard and containment scores.
- **`collections` (`collection_a.jsonl`, `collection_b.jsonl`, `collection_b_truth.jsonl`)** — 2,000 reference documents in A and 1,500 query documents in B (550 planted from A + 950 new) for end-to-end dataset overlap testing.

Unit tests run 100% offline using the stratified fixture in `contracts/test_pairs_fixture.json`. The full JSONL files are downloaded into `.cache/hf_benchmark/` on first evaluation run.

## Benchmark Results

Measured with default rules (`contracts/dedup_rules.json`):

| Evaluation | Accuracy | Precision | Recall | F1 | Key Detail |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`pairs.jsonl` (3,500 pairs)** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | `3,500 / 3,500` (`FP=0, FN=0`); Template-sibling FP rate: **0.00%** (0/500); Partial-overlap exact recall: **100.00%** (500/500) |
| **`collection_b` in `collection_a` (1,500 × 2,000)** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | `1,500 / 1,500` (`FP=0, FN=0`); **550/550** planted caught (`36.67%`); **50/50** truncated caught; **950/950** new records kept clean (`99.82%` exact source lineage) |

*Scope limit:* This benchmark tests surface, structural, containment, and templated factual variations. True semantic paraphrases or cross-lingual translations with low surface overlap still require embedding or LLM escalation.

## Diagrams

### Multi-Stage Zero-LLM Deduplication Flow

```text
Raw Documents
     |
     v
[1. normalize.py]   Raw SHA-256 + NFKC Canonical SHA-256 + Fact Anchors
     |
     +---> Hash match? --------------------> exact_duplicate (O(N), zero error)
     |
     v
[2. minhash.py]     Char 5-gram / Word 3-gram + Pure/datasketch LSH
     |              + MinHashLSHEnsemble (directional containment)
     v
[3. cluster.py]     Candidate Pair Classifier:
     |
     +---> Same word multiset? ------------> near_duplicate (sentence reorder)
     +---> Containment >= 0.985 & wr >=0.78> near_duplicate (header/footer wrap)
     +---> Containment >= 0.88  & wr < 0.78> partial_overlap (trunc / merged)
     +---> J_c5 >= 0.735, J_w1 >= 0.82,
     |     & Fact Anchors Equal -----------> near_duplicate (light edit)
     +---> Anchor Conflict (J_c5 >= 0.35) -> template_sibling (BLOCKED merge)
     |
     v
[4. Union-Find]     Cluster true duplicates; keep template siblings separate
```

### Benchmark Results Across All 11 Transformations (`pairs.jsonl`, 3,500 pairs)

```text
TRANSFORMATION       COUNT   PREDICTED CLASSIFICATION (100% Accuracy, FP=0, FN=0)
-----------------------------------------------------------------------------------
exact_copy            200    [####################] 200 exact_duplicate
format_only           300    [####################] 300 exact_duplicate
unicode_only          200    [####################] 200 exact_duplicate
boilerplate_added     300    [####################] 300 near_duplicate
sentence_reorder      300    [####################] 300 near_duplicate
light_edit            400    [####################] 400 near_duplicate
truncated             250    [####################] 250 partial_overlap
merged_into_longer    250    [####################] 250 partial_overlap
heavy_rewrite         300    [###################.] 291 template_sibling | 9 keep
template_sibling      500    [####################] 498 template_sibling | 2 keep
unrelated             500    [####################] 500 unrelated (keep)
```

### Collection B-in-A Audit (`1,500 × 2,000` via LSH + `MinHashLSHEnsemble`)

```text
Planted Duplicates (550 / 1,500 = 36.67%)   [##########          ] 550/550 caught (100%)
  - Exact (copy/format/unicode)             300 exact_duplicate
  - Near (edit/boilerplate/reorder)         200 near_duplicate
  - Partial (truncated)                      50 partial_overlap
New Non-Duplicates (950 / 1,500 = 63.33%)   [####################] 950/950 blocked (0 FP)
```

*Static SVG plots are also available in [`docs/charts/`](docs/charts/).*

## Project Layout

```text
file-dedup-minhash-lab/
├── src/dedup_lab/
│   ├── normalize.py      # NFKC canonicalization, raw/canonical SHA-256, fact-anchor extraction
│   ├── shingle.py        # char 5-gram & word 3-gram shingles, Jaccard, containment, word ratio
│   ├── minhash.py        # Pure-Python affine MinHash + LSH & datasketch 2.1.0 LSH / LSHEnsemble
│   ├── cluster.py        # Union-Find, multi-signal pair classifier, template guard, pipeline
│   └── cli.py            # Typer + Rich CLI (compare, cluster, overlap, sweep)
├── eval/
│   ├── metrics.py        # Accuracy, P/R/F1, template FP rate, partial-overlap recall, collection audit
│   └── sweep_thresholds.py
├── contracts/
│   ├── dedup_rules.json        # Tunable thresholds & clustering policy
│   └── test_pairs_fixture.json # Offline 22-pair stratified contract fixture
├── docs/charts/                # Benchmark SVG charts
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
