# Which returns need inspection?

Replication materials for [Erfan Karimi](https://karimi-erfan.github.io)’s MSc thesis in Business Administration at the University of Rome “Tor Vergata” (2026). Supervisor: Prof. Corrado Cerruti.

[Full thesis · PDF](docs/Erfan-Karimi-MSc-Thesis.pdf) · [Study and results](https://karimi-erfan.github.io/research/) · [Open in Colab](https://colab.research.google.com/github/karimi-erfan/ecommerce-return-disposition-genai/blob/main/notebooks/01_thesis_replication_walkthrough.ipynb) · [ORCID](https://orcid.org/0009-0009-6802-087X) · [Citation](#citation)

## Reproduce the results

Run these commands from the repository root with Python 3.10 or later. The recorded predictions let you check the tables without an API key or a new model run.

```bash
python3 scripts/reproduce_tables.py
python3 -m unittest discover -s tests
python3 scripts/generate_figures.py --check
```

[![Replication tests](https://github.com/karimi-erfan/ecommerce-return-disposition-genai/actions/workflows/ci.yml/badge.svg)](https://github.com/karimi-erfan/ecommerce-return-disposition-genai/actions/workflows/ci.yml)

## Study design

Can a language model distinguish a defect from a design feature in a clothing review? The study uses customer reviews as a proxy for return comments. The reference labels describe evidence in text. The dataset contains no warehouse inspection records.

1. **Sampling.** From 23,486 [apparel reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews), I selected 20 for calibration and 340 for evaluation. I oversampled low-rated and non-recommended reviews.
2. **Human coding.** Two independent human coders worked without star ratings. They resolved 19 disagreements by discussion. The [guideline](docs/annotation_guideline.md) describes the three classes.
3. **Comparison.** I tested a zero-shot language model and keyword rules against the same consensus labels. The [prompt](prompts/system_prompt.txt) and [coding sheet](data/annotations_340.csv) document the inputs and decisions.

## Findings

The language model flagged all 36 damage cases, with 11 false alarms. It assigned the wrong severity in five damage cases. The keyword rules missed 18 damage cases and raised 12 false alarms. The exact 95% upper bound for the model’s missed-damage rate was 9.7%.

### Agreement (Tables 4.1 & 4.3)

![Cohen's kappa with 95% bootstrap confidence intervals](figures/fig1_kappa_bootstrap_ci.svg)

| Comparison | N | Raw Agreement | Cohen's κ | 95% Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: |
| Coder 1 vs. Coder 2 (blind pre-discussion) | 340 | 94.41% | **0.69** | `[0.58, 0.79]` |
| **Zero-Shot GenAI (Run 1) vs. Human Consensus** | 340 | 95.29% | **0.79** | `[0.69, 0.88]` |
| Zero-Shot GenAI Run 1 vs. Run 2 (self-consistency) | 340 | 97.35% | **0.89** | — |
| **Legacy Keyword NLP vs. Human Consensus** | 340 | 90.59% | **0.48** | `[0.32, 0.62]` |

The model alone classified 28 reviews correctly. The keyword baseline alone classified 12 correctly. The paired McNemar test compared accuracy (χ² = 5.63, p = 0.018). Across five keyword variants, κ ranged from 0.40 to 0.48. Overlapping intervals for human and model agreement do not establish equivalence.

### Screening errors and estimated costs (Tables 4.6, 4.9, 4.10 & 4.12)

![Asymmetric error profile and weighted cost sensitivity](figures/fig2_error_asymmetry_pdv.svg)

| Metric | Zero-Shot GenAI | Legacy Keyword NLP | Statistical / Cost Benchmark |
| :--- | :---: | :---: | :--- |
| **Missed-Damage Errors** *(damaged labeled Resellable)* | **0 / 36 (0.0%)** | **18 / 36 (50.0%)** | Fisher's exact p = 4.38 × 10⁻⁷ |
| Paired Exact Binomial Test *(n = 36 damaged)* | 0 missed only | 18 missed only | Exact two-sided p = 7.63 × 10⁻⁶ |
| Clopper–Pearson Exact 95% CI *(missed damage)* | `[0.0%, 9.7%]` | `[32.9%, 67.1%]` | Non-overlapping exact 95% bounds |
| False-Alarm Rate *(Resellable flagged for check)* | 11 / 304 (3.6%) | 12 / 304 (3.9%) | Exact 95% CIs `[1.8%, 6.4%]` vs. `[2.1%, 6.8%]` |
| Screening Sensitivity *(damaged routed to staff)* | 100.0% (36/36) | 50.0% (18/36) | Specificity: 96.4% vs. 96.1% |
| **Avoidable Repeat-Return Cost Floor** *($50 item, 26.5% Optoro)* | **$0.00** | **$238.50** ($13.25/item) | **≥ $662.50** per 100 damaged items |

The cost scenario assumes a $50 item and a processing cost of 26.5% of its value. If each missed defect caused one more return, 18 misses would cost $238.50 in processing. This estimate excludes staff time spent on false alarms.

---

## Repository structure

```text
ecommerce-return-disposition-genai/
├── prompts/
│   └── system_prompt.txt            # Verbatim Appendix A zero-shot system prompt
├── docs/
│   ├── Erfan-Karimi-MSc-Thesis.pdf  # Original thesis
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

## Optional analyses and verification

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

## Data provenance and scope

- The 23,486-review source dataset is hosted on Kaggle ([Nicapotato, 2018](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews)) and is not redistributed in full here.
- `data/annotations_340.csv` stores the 340 main-sample Kaggle row indices, department and rating metadata, independent blind human labels (`coder_1`, `coder_2`), consensus benchmark (`final_consensus`), both stateless zero-shot LLM runs (`genai_run1`, `genai_run2`), and the Appendix D baseline predictions (`legacy_nlp`). No raw Kaggle review text is redistributed in this file.
- `data/appendix_b_sample.csv` contains the representative subset published in Appendix B of the thesis. `data/verified_thesis_tables.json` holds the exact Chapter 4 confusion matrices, McNemar counts, keyword sensitivity results, department breakdowns, and satisfaction summaries.
- A field test would pair new return comments with inspection records. The public reviews may have appeared in model pre-training.

---

## Citation

If you use this code, prompt rubric, or cost-sensitive evaluation framework, please cite:

```bibtex
@mastersthesis{karimi2026return,
  author  = {Karimi, Erfan},
  title   = {Predicting E-Commerce Return Disposition from Customer Reviews: A Comparative Evaluation of Generative AI, Human Annotation, and Legacy NLP},
  school  = {University of Rome ``Tor Vergata'', School of Economics},
  year    = {2026},
  url     = {https://raw.githubusercontent.com/karimi-erfan/ecommerce-return-disposition-genai/main/docs/Erfan-Karimi-MSc-Thesis.pdf},
  type    = {Master of Science Thesis in Business Administration}
}
```
