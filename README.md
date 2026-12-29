# Predicting E-Commerce Return Disposition from Customer Reviews

[![Replication & Statistical Tests](https://github.com/karimi-erfan/ecommerce-return-disposition-genai/actions/workflows/ci.yml/badge.svg)](https://github.com/karimi-erfan/ecommerce-return-disposition-genai/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/karimi-erfan/ecommerce-return-disposition-genai/blob/main/notebooks/01_thesis_replication_walkthrough.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Release](https://img.shields.io/badge/Version-v1.3.0-2ea44f.svg)](CITATION.cff)

Companion replication code, verbatim system prompt, legacy NLP baseline, and statistical evaluation routines for the Master of Science thesis:

> **Karimi, E. (2026).** *Predicting E-Commerce Return Disposition from Customer Reviews: A Comparative Evaluation of Generative AI, Human Annotation, and Legacy NLP*. MSc Thesis in Business Administration, School of Economics, University of Rome "Tor Vergata" (Supervisor: Prof. Corrado Cerruti).

[Full MSc thesis (108 pages)](docs/Erfan-Karimi-MSc-Thesis.pdf)

---

## 1. Research Question and Design

Reverse-logistics studies usually model product return disposition from structured reason codes after warehouse arrival. Voice-of-Customer (VoC) text mining focuses on sentiment and churn instead. This thesis tests whether a general-purpose large language model used zero-shot (no fine-tuning) can predict returned apparel condition directly from free-text reviews. It checks whether reliability matches human coders and compares error asymmetry against a keyword baseline weighted by repeat-return costs.

- **Source Corpus:** *Women's E-Commerce Clothing Reviews* ([Nicapotato, 2018](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews); 23,486 rows, 22,641 non-empty reviews). Physical-condition language appears in 10.6% of all reviews (~17% among low-rated or non-recommended items), so the annotation set was oversampled toward negative reviews.
- **Three-Stage Blind Human Protocol (360 reviews):**
  1. 20 calibration reviews coded independently and discussed in full to fix two tie-breaking rules (`functional outcome over keyword presence` and `customer statement of irreparability determinative`). These 20 cases are excluded from Chapter 4 metrics.
  2. 340 main-sample reviews coded independently by two human coders **blind to star ratings and recommendation indicators** into `Resellable`, `Minor Damage`, or `Severe Damage`.
  3. 19 disagreements resolved via the two calibration rules to form the consensus benchmark.
- **Stateless Zero-Shot LLM vs. Legacy NLP:** Each of the 340 reviews was sent in an isolated, zero-history API call using **OpenAI GPT-6 Luna** (`openai/gpt-6-luna`, `high` reasoning effort, 7 October 2026). Two independent runs totaled 680 requests and cost $0.06 using [`prompts/system_prompt.txt`](prompts/system_prompt.txt). The benchmark baseline uses the same defect vocabulary with word-boundary regex rules ([`src/legacy_nlp_baseline.py`](src/legacy_nlp_baseline.py)).

```mermaid
flowchart LR
    A["Kaggle Corpus<br/>23,486 Apparel Reviews"] --> B["Calibration Round<br/>20 Reviews → 2 Rules"]
    B --> C["Blind Coding<br/>340 Reviews × 2 Human Coders"]
    C --> D["Human Consensus<br/>κ = 0.69 (pre-discussion)"]
    C --> E["Stateless Zero-Shot LLM<br/>Run 1 & Run 2 ($0.06)"]
    C --> F["Legacy Keyword NLP<br/>Variants A–E (Appendix D)"]
    D --> G["Evaluation & PDV Cost Floor<br/>κ, McNemar, Fisher, Exact CIs"]
    E --> G
    F --> G
    G --> H["Phased HITL Routing<br/>Fast-Track / Check / Digital Andon"]
```

---

## 2. Headline Empirical Findings (N = 340 Main Evaluation Set)

### 2.1 Inter-Rater and Classifier Reliability (Tables 4.1 & 4.3)

![Cohen's kappa with 95% bootstrap confidence intervals](figures/fig1_kappa_bootstrap_ci.svg)

| Comparison | N | Raw Agreement | Cohen's κ | 95% Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: |
| Coder 1 vs. Coder 2 (blind pre-discussion) | 340 | 94.41% | **0.69** | `[0.58, 0.79]` |
| **Zero-Shot GenAI (Run 1) vs. Human Consensus** | 340 | 95.29% | **0.79** | `[0.69, 0.88]` |
| Zero-Shot GenAI Run 1 vs. Run 2 (self-consistency) | 340 | 97.35% | **0.89** | — |
| **Legacy Keyword NLP vs. Human Consensus** | 340 | 90.59% | **0.48** | `[0.32, 0.62]` |

Continuity-corrected McNemar testing gives χ² = 5.63, p = 0.018 (28 solved by GenAI only vs. 12 by Legacy NLP only). Across five keyword-list variants (Table 4.5), Legacy NLP stayed between κ = 0.40 and κ = 0.48. Because the bootstrap intervals overlap (`[0.69, 0.88]` vs. `[0.58, 0.79]`), zero-shot LLM reliability is **comparable to** human coders rather than demonstrably higher.

### 2.2 Error Asymmetry, Exact Intervals, and Cost Floor (Tables 4.6, 4.9, 4.10 & 4.12)

![Asymmetric error profile and weighted cost sensitivity](figures/fig2_error_asymmetry_pdv.svg)

| Metric | Zero-Shot GenAI | Legacy Keyword NLP | Statistical / Cost Benchmark |
| :--- | :---: | :---: | :--- |
| **Missed-Damage Errors** *(damaged labeled Resellable)* | **0 / 36 (0.0%)** | **18 / 36 (50.0%)** | Fisher's exact p = 4.38 × 10⁻⁷ |
| Paired Exact Binomial Test *(n = 36 damaged)* | 0 missed only | 18 missed only | Exact two-sided p = 7.63 × 10⁻⁶ |
| Clopper–Pearson Exact 95% CI *(missed damage)* | `[0.0%, 9.7%]` | `[32.9%, 67.1%]` | Non-overlapping exact 95% bounds |
| False-Alarm Rate *(Resellable flagged for check)* | 11 / 304 (3.6%) | 12 / 304 (3.9%) | Exact 95% CIs `[1.8%, 6.4%]` vs. `[2.1%, 6.8%]` |
| Screening Sensitivity *(damaged routed to staff)* | 100.0% (36/36) | 50.0% (18/36) | Specificity: 96.4% vs. 96.1% |
| **Avoidable Repeat-Return Cost Floor** *($50 item, 26.5% Optoro)* | **$0.00** | **$238.50** ($13.25/item) | **≥ $662.50** per 100 damaged items |

All 16 GenAI disagreements erred toward caution. Eleven resellable items went to inspection, and five neighboring-tier swaps still triggered review. By contrast, 18 of 32 Legacy NLP errors sent damaged garments back to sellable stock due to context, tense, and modality blindness.

---

## 3. Repository Structure

```text
ecommerce-return-disposition-genai/
├── prompts/
│   └── system_prompt.txt            # Verbatim Appendix A zero-shot system prompt
├── docs/
│   └── annotation_guideline.md      # 3-stage blind coding protocol + HITL & Digital Andon tables
├── data/
│   ├── annotations_340.csv          # Row-level 340-review codings, Kaggle indices & labels (no raw text)
│   ├── appendix_b_sample.csv        # Appendix B representative reviews & resolved disagreements
│   └── verified_thesis_tables.json  # Published Chapter 4 confusion matrices & contingency counts
├── figures/
│   ├── fig1_kappa_bootstrap_ci.svg  # Deterministic SVG: Cohen's κ & 95% bootstrap CIs (Fig. 4.1)
│   └── fig2_error_asymmetry_pdv.svg # Deterministic SVG: Error rates & weighted cost (Tables 4.9/4.11)
├── src/
│   ├── reliability_stats.py         # Kappa, bootstrap, McNemar, Fisher, exact binomial, Clopper–Pearson
│   ├── legacy_nlp_baseline.py       # Pre-compiled Appendix D baseline + Table 4.5 variants A–E
│   ├── pdv_model.py                 # PDV cost floor, half-up rounding & cost-ratio sensitivity
│   └── genai_classifier.py          # Stateless retry-enabled CLI (--runs 2, --output JSONL)
├── notebooks/
│   └── 01_thesis_replication_walkthrough.ipynb  # Interactive Google Colab / Jupyter walkthrough
├── scripts/
│   ├── reproduce_tables.py          # Recomputes Chapter 4 tables (supports --annotations CSV)
│   ├── generate_figures.py          # Builds & verifies SVG charts (--check for CI drift gate)
│   └── verify_kaggle_corpus.py      # Verifies external Kaggle CSV counts & baseline prevalence
├── tests/
│   └── test_replication.py          # Automated verification suite (tables, NLP variants, SVGs, notebook)
├── pyproject.toml                   # Packaging metadata, optional [scientific] extras, Ruff config
├── .zenodo.json                     # Zenodo archive metadata (ORCID-linked for DOI minting)
└── CITATION.cff                     # Machine-readable citation metadata
```

---

## 4. Quickstart & Verification

The package runs on Python 3.10+ with zero mandatory third-party dependencies (standard-library fallbacks match NumPy/SciPy outputs). You can also run every table, test, and baseline demo directly in your browser using the [interactive Google Colab notebook](https://colab.research.google.com/github/karimi-erfan/ecommerce-return-disposition-genai/blob/main/notebooks/01_thesis_replication_walkthrough.ipynb).

```bash
# 1. Optional editable install with NumPy/SciPy
pip install -e ".[scientific]"

# 2. Run the automated verification suite (pure Python or scientific stack)
python3 -m unittest discover -s tests -v

# 3. Reproduce all Chapter 4 tables row-by-row from data/annotations_340.csv
python3 scripts/reproduce_tables.py
# Optional: join raw Kaggle review text locally to re-run Legacy NLP variants A-E
python3 scripts/reproduce_tables.py --kaggle-csv "/path/to/Womens Clothing E-Commerce Reviews.csv"

# 4. Regenerate or verify deterministic SVG charts
python3 scripts/generate_figures.py --check

# 5. Validate the stateless zero-shot prompt CLI (no API key needed)
python3 -m src.genai_classifier --dry-run

# 6. Optional: verify the external Kaggle CSV locally (never committed to Git)
python3 scripts/verify_kaggle_corpus.py --kaggle-csv "/path/to/Womens Clothing E-Commerce Reviews.csv"
```

To run two stateless passes via OpenRouter or OpenAI, set an API key and pass any compatible model ID. Using `openai/gpt-6-luna` with `--reasoning-effort high` matches the thesis setup:

```bash
export OPENROUTER_API_KEY="your_key_here"
python3 -m src.genai_classifier \
  --csv data/appendix_b_sample.csv \
  --model openai/gpt-6-luna \
  --reasoning-effort high \
  --runs 2 \
  --output results/sample_predictions.jsonl
```

---

## 5. Scope Boundaries and Data Provenance

- The 23,486-review source dataset is hosted on Kaggle ([Nicapotato, 2018](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews)) and is not redistributed in full here.
- `data/annotations_340.csv` stores the 340 main-sample Kaggle row indices, department and rating metadata, independent blind human labels (`coder_1`, `coder_2`), consensus benchmark (`final_consensus`), both stateless zero-shot LLM runs (`genai_run1`, `genai_run2`), and the Appendix D baseline predictions (`legacy_nlp`). No raw Kaggle review text is redistributed in this file.
- `data/appendix_b_sample.csv` contains the representative subset published in Appendix B of the thesis. `data/verified_thesis_tables.json` holds the exact Chapter 4 confusion matrices, McNemar counts, keyword sensitivity results, department breakdowns, and satisfaction summaries.
- Observing 0/36 missed damages gives an exact 95% Clopper–Pearson upper bound of 9.7%. Operational use therefore requires phased Human-in-the-Loop auditing ([`docs/annotation_guideline.md`](docs/annotation_guideline.md)) rather than unmonitored automation.

---

## Citation

If you use this code, prompt rubric, or cost-sensitive evaluation framework, please cite:

```bibtex
@mastersthesis{karimi2026return,
  author  = {Karimi, Erfan},
  title   = {Predicting E-Commerce Return Disposition from Customer Reviews: A Comparative Evaluation of Generative AI, Human Annotation, and Legacy NLP},
  school  = {University of Rome ``Tor Vergata'', School of Economics},
  year    = {2026},
  type    = {Master of Science Thesis in Business Administration}
}
```
