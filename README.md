# file-dedup-minhash-lab

I built a fast, zero-LLM text and file deduplication lab in pure Python (`datasketch==2.1.0`) because I wanted to clean up messy document folders without paying an API bill just to find out whether two files are the same draft. This is **Part 1** of my 6-part offline toolkit for my standalone Rust desktop app.

## Why I built this

Everyone's Downloads folder eventually turns into a small museum of `report_FINAL_v3_REAL(2).docx`, `report_FINAL_v3_REAL_fixed.docx`, and a copy of the same memo pasted inside an email thread, all sneaking past SHA-256 because somebody hit the spacebar twice.

When I tested standard deduplication scripts on real office files, they kept making two opposite mistakes:

1. **Missing real duplicates:** Slight formatting edits, Unicode quirks, reordered paragraphs, forwarded email wrappers, or a short excerpt pasted inside a longer file slip right past exact hashes and plain Jaccard cutoffs.
2. **Merging files that are not duplicates:** Two vendors sharing an Arial table layout does not make their bills duplicates, and collapsing March's invoice into April's (or merging an amended contract where `46 business days` changed to `44 business days`) just because they share 60-95% of their boilerplate is a fast way to ruin your records.

I wrote this pipeline to catch **exact copies**, **edited drafts**, **partial overlaps**, and **template siblings** deterministically on a CPU, then tested every rule against labeled ground truth.

## How it works in plain English

I run four cheap checks in order so easy cases finish immediately and subtle lookalikes get caught before anything merges:

1. **Instant exact and cleaned hashing:** I hash the raw bytes first, then strip formatting, case, punctuation, and Unicode quirks so byte-identical copies and re-formatted clones collapse right away.
2. **Fast candidate lookup:** Instead of comparing every file against every other file, I break text into small character and word windows and use MinHash sketches to pull only plausible matches, including short files tucked inside longer ones.
3. **Reorder and wrapper detection:** Comparing word counts lets me catch shuffled paragraphs and separate an email header/footer wrapper from a genuinely truncated excerpt.
4. **Fact-anchor template guard:** Before merging two high-overlap files, I check numbers, dates, IDs, and proper nouns. If one contract says `46 days` and the other says `44 days`, I block the merge and label them `template_sibling` instead of `near_duplicate`.

## Benchmark results

I evaluated the default rules (`contracts/dedup_rules.json`) on [`JimmyParker-Verycore/near-duplicate-text-benchmark`](https://huggingface.co/datasets/JimmyParker-Verycore/near-duplicate-text-benchmark) (CC BY 4.0, synthetic, English), covering `3,500` labeled pairs across `11` transformations (`exact_copy`, `format_only`, `unicode_only`, `boilerplate_added`, `light_edit`, `sentence_reorder`, `truncated`, `merged_into_longer`, `heavy_rewrite`, `template_sibling`, `unrelated`) plus a `1,500 x 2,000` collection overlap audit (`2,000` reference documents in `collection_a.jsonl` and `1,500` query documents in `collection_b.jsonl`: `550` planted from A + `950` new, verified against `collection_b_truth.jsonl`).

| Evaluation | Accuracy | Precision | Recall | F1 | Key detail |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`pairs.jsonl` (3,500 pairs)** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | `3,500 / 3,500` (`FP=0, FN=0`); Template-sibling FP rate: **0.00%** (0/500); Partial-overlap exact recall: **100.00%** (500/500) |
| **`collection_b` in `collection_a` (1,500 × 2,000)** | **100.00%** | **1.0000** | **1.0000** | **1.0000** | `1,500 / 1,500` (`FP=0, FN=0`); **550/550** planted caught (`36.67%`); **50/50** truncated caught; **950/950** new records kept clean (`99.82%` exact source lineage) |

*Scope limit:* I built this stage for surface, structural, containment, and templated factual variations. Heavy semantic paraphrases or cross-lingual translations with low surface overlap belong in downstream vector search rather than surface shingling.

## Charts

### Threshold sweep: F1 vs. template-sibling false positives
![Threshold Sweep: F1 vs Template Sibling False Positive Rate](docs/charts/threshold_sweep.svg)

### Jaccard similarity vs. max directional containment (3,500 pairs)
![Char 5-gram Jaccard vs Max Directional Containment](docs/charts/jaccard_vs_containment.svg)

### Predicted classification across all 11 transformations
![Classification Breakdown by Benchmark Transformation](docs/charts/transformation_breakdown.svg)

## Where this fits in my 6-part stack

| Part | Project | Job in my standalone Rust desktop app | Status |
| :---: | :--- | :--- | :---: |
| **1** | **[`file-dedup-minhash-lab`](https://github.com/codexversailles/file-dedup-minhash-lab)** *(this repo)* | Find exact and near-duplicate files without merging lookalike templates (`100%` benchmark) | **Done** |
| **2** | [`doc-context-tax-debugger`](https://github.com/codexversailles/doc-context-tax-debugger) | Strip extraction noise and export the shared `4,096`-token BPE vocabulary | Done |
| **3** | [`scratch-hybrid-file-search`](https://github.com/codexversailles/scratch-hybrid-file-search) | Fast offline search combining SQLite keywords and meaning vectors | Done |
| **4** | [`tiny-doc-router-scratch`](https://github.com/codexversailles/tiny-doc-router-scratch) | Sort, date, and safely rename files offline | Done |
| **5** | `mini-file-action-lm` *(Private)* | Tiny self-built command model turning plain requests into safe JSON plans | Done |
| **6** | `mcp-sandboxed-file-janitor` *(Private)* | Sandboxed runner with confirmation hashes, quarantine, and one-command undo | Done |

## Setup and usage (Windows PowerShell)

Unit tests run 100% offline using the stratified 22-pair fixture in `contracts/test_pairs_fixture.json`. The full JSONL benchmark files download into `.cache/hf_benchmark/` on the first evaluation run.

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

### Run the full benchmark sweep and generate Plotly charts

```powershell
dedup-lab sweep --out-dir eval_outputs
```

Outputs `eval_report.json`, `threshold_sweep.html`, and `jaccard_vs_containment.html` inside `eval_outputs/`.

<details>
<summary><strong>Under the hood and tech specs</strong></summary>

### Four-stage deterministic pipeline
1. **Exact & canonical hashing (`normalize.py`):** Computes a raw SHA-256 hash (catches byte-identical copies) and a normalized SHA-256 hash after NFKC normalization, case folding, punctuation removal, and whitespace collapsing (catches formatting and Unicode variants in $O(N)$ time).
2. **Candidate retrieval via MinHash LSH & LSH Ensemble (`shingle.py`, `minhash.py`):** Splits normalized text into char 5-grams and word 3-grams, indexing documents with both a pure-Python affine `PureMinHash` + optimal $(b, r)$ `PureMinHashLSH` and `datasketch==2.1.0` (`MinHashLSH` for Jaccard similarity and `MinHashLSHEnsemble` for sub-linear asymmetric containment queries).
3. **Structural invariants & word-count containment split (`cluster.py`):**
   - **Word-multiset reorder detection:** Identical normalized token multisets catch reordered sentences/clauses in $O(|W|)$ time.
   - **Heaps'-Law-aware length ratio:** Measures length asymmetry on normalized word counts ($\rho_w = \frac{\min(|W_A|, |W_B|)}{\max(|W_A|, |W_B|)}$) rather than deduplicated char 5-gram sets, cleanly separating short header/footer wrappers (`boilerplate_added`, $\rho_w \ge 0.78$) from truncated excerpts and multi-record merges (`partial_overlap`, $\rho_w < 0.78$).
4. **SpotSigs-style fact-anchor consistency & Union-Find clustering (`cluster.py`):** Before case folding, extracts **fact anchors** (numbers, dates/times, alphanumeric serials/codes, and mid-sentence proper nouns). High lexical overlap (`char-5 Jaccard >= 0.735` and `word-1 Jaccard >= 0.82`) merges as `near_duplicate` **only when fact anchors are consistent**; any factual conflict (`46 days` vs. `44 days`, different IDs, parties, or locations) blocks Union-Find merging as a `template_sibling`.

### Project layout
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

</details>
