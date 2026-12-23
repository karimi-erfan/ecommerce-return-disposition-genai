# Predicting E-Commerce Return Disposition from Customer Reviews

[![Replication & Statistical Tests](https://github.com/karimi-erfan/ecommerce-return-disposition-genai/actions/workflows/ci.yml/badge.svg)](https://github.com/karimi-erfan/ecommerce-return-disposition-genai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Replication Package](https://img.shields.io/badge/Status-MSc%20Thesis%20Replication-2ea44f.svg)](CITATION.cff)

Companion replication code, verbatim system prompt, legacy NLP baseline, and statistical evaluation routines for the Master of Science thesis:

> **Karimi, E. (2026).** *Predicting E-Commerce Return Disposition from Customer Reviews: A Comparative Evaluation of Generative AI, Human Annotation, and Legacy NLP*. MSc Thesis in Business Administration, School of Economics, University of Rome "Tor Vergata" (Supervisor: Prof. Corrado Cerruti).

---

## 1. Research Question and Design

Reverse-logistics research usually models product return disposition using structured reason codes after physical warehouse arrival, whereas Voice-of-Customer (VoC) text mining focuses on sentiment and churn. This study tests whether a general-purpose large language model used zero-shot (without task-specific fine-tuning) can predict the physical disposition tier of returned apparel directly from unstructured customer text at human-level reliability, and how its error asymmetry compares with a rule-based keyword baseline when weighted by repeat-return processing costs.

- **Source Corpus:** *Women's E-Commerce Clothing Reviews* ([Nicapotato, 2018](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews); `23,486` total rows, `22,641` non-empty text reviews). Because physical-condition language appears in `10.6%` of all reviews (`~17%` among low-rated or non-recommended items), the annotation sample was oversampled toward negative reviews so damage classes could be evaluated with sufficient counts.
- **Three-Stage Blind Human Protocol (`360` reviews):**
  1. `20` calibration reviews coded independently and discussed in full to establish two explicit tie-breaking rules (`functional outcome over keyword presence`; `customer statement of irreparability determinative`), excluded from Chapter 4 test metrics.
  2. `340` main-sample reviews coded independently by two human raters **blind to star ratings and recommendation indicators** into three disposition classes mapped to the circular-economy waste hierarchy: `Resellable` (direct restock), `Minor Damage` (repair/refurbishment), and `Severe Damage` (scrap/recycling after human check).
  3. Disagreements (`19/340`) resolved via the two pre-agreed calibration rules to form the human consensus benchmark.
- **Stateless Zero-Shot LLM vs. Rule-Based NLP:** Each of the `340` reviews was classified in an isolated, zero-history API call (`680` total requests across Run 1 and Run 2; total API compute cost `$0.06`) using the verbatim rubric in [`prompts/system_prompt.txt`](prompts/system_prompt.txt), and compared against a word-boundary regular-expression baseline built from the exact same defect vocabulary ([`src/legacy_nlp_baseline.py`](src/legacy_nlp_baseline.py)).

---

## 2. Headline Empirical Findings (`N = 340` Main Evaluation Set)

### 2.1 Inter-Rater and Classifier Reliability (Tables 4.1 & 4.3)

| Comparison | N | Raw Agreement | Cohen's κ | 95% Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: |
| Coder 1 vs. Coder 2 (blind pre-discussion) | 340 | 94.41% | **0.69** | `[0.58, 0.79]` |
| **Zero-Shot GenAI (Run 1) vs. Human Consensus** | 340 | 95.29% | **0.79** | `[0.69, 0.88]` |
| Zero-Shot GenAI Run 1 vs. Run 2 (self-consistency) | 340 | 97.35% | **0.89** | — |
| **Legacy Keyword NLP vs. Human Consensus** | 340 | 90.59% | **0.48** | `[0.32, 0.62]` |

*Paired accuracy comparison:* Continuity-corrected McNemar test gives $\chi^2 = 5.63$, $p = 0.018$ (`28` reviews solved by GenAI only vs. `12` by Legacy NLP only). Across five reasonable keyword-list specifications (Variants A–E, Table 4.5), the keyword baseline remained between $\kappa = 0.40$ and $\kappa = 0.48$. Because the GenAI and human inter-rater bootstrap intervals overlap (`[0.69, 0.88]` vs. `[0.58, 0.79]`), the study concludes that zero-shot LLM reliability is **comparable to** human inter-rater agreement rather than superior to human coders.

### 2.2 Error Asymmetry, Exact Binomial Intervals, and Cost Floor (Tables 4.6, 4.9, 4.10 & 4.12)

| Metric | Zero-Shot GenAI | Legacy Keyword NLP | Statistical / Cost Benchmark |
| :--- | :---: | :---: | :--- |
| **Missed-Damage Errors** *(Damaged classified as Resellable)* | **0 / 36 (0.0%)** | **18 / 36 (50.0%)** | Fisher's exact $p = 4.38 \times 10^{-7}$ |
| Clopper–Pearson Exact 95% CI (Missed Damage) | `[0.0%, 9.7%]` | `[32.9%, 67.1%]` | Non-overlapping exact 95% bounds |
| False-Alarm Rate *(Resellable flagged for check)* | `11 / 304 (3.6%)` | `12 / 304 (3.9%)` | Exact 95% CIs `[1.8%, 6.4%]` vs. `[2.1%, 6.8%]` |
| Screening Sensitivity *(Damaged items routed to staff)* | `100.0% (36/36)` | `50.0% (18/36)` | Specificity: `96.4%` vs. `96.1%` |
| **Avoidable Repeat-Return Cost Floor** *(at \$50 item, 26.5% Optoro)* | **\$0.00** | **\$238.50** (`$13.25/item`) | **≥ \$662.50** per 100 damaged items |

All `16` GenAI disagreements with human consensus were errors of caution (`11` resellable items routed to inspection) or neighboring-tier damage differences (`5` minor/severe swaps that still trigger human inspection). By contrast, `18` of the `32` Legacy NLP errors sent genuinely damaged garments straight back to sellable stock due to context, tense, and modality blindness.

---

## 3. Repository Structure

```text
ecommerce-return-disposition-genai/
├── prompts/
│   └── system_prompt.txt            # Verbatim Appendix A zero-shot system prompt
├── docs/
│   └── annotation_guideline.md      # 3-stage blind coding protocol + HITL & Digital Andon tables
├── data/
│   ├── appendix_b_sample.csv        # Appendix B representative reviews & resolved disagreements
│   └── verified_thesis_tables.json  # Published Chapter 4 confusion matrices & contingency counts
├── src/
│   ├── reliability_stats.py         # Cohen's kappa, bootstrap CIs, McNemar, Fisher, Clopper-Pearson
│   ├── legacy_nlp_baseline.py       # Appendix D word-boundary baseline + Table 4.5 variants A-E
│   ├── pdv_model.py                 # Predictive Disposition Value (PDV) & cost-ratio sensitivity
│   └── genai_classifier.py          # Stateless 1-review-per-request JSON API classifier
├── scripts/
│   └── reproduce_tables.py          # Recomputes and prints Chapter 4 tables in <1 second
├── tests/
│   └── test_replication.py          # Automated verification suite for all reported thesis statistics
└── CITATION.cff                     # Machine-readable citation metadata
```

---

## 4. Quickstart & Verification

The package runs on Python 3.10+ using standard library fallbacks (or `numpy` and `scipy` when installed):

```bash
# 1. Run the automated statistical verification suite
python3 -m unittest discover -s tests -v

# 2. Reproduce Chapter 4 reliability, Clopper-Pearson, screening, and PDV tables
python3 scripts/reproduce_tables.py

# 3. Validate the stateless zero-shot prompt pipeline (dry run, no API key needed)
python3 -m src.genai_classifier --dry-run
```

To classify new reviews via an OpenAI-compatible endpoint (OpenRouter or OpenAI):

```bash
export OPENROUTER_API_KEY="your_key_here"
python3 -m src.genai_classifier --csv data/appendix_b_sample.csv --model openai/gpt-4o-mini
```

---

## 5. Scope Boundaries and Data Provenance

- The underlying `23,486`-review source dataset is publicly hosted on Kaggle ([Nicapotato, 2018](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews)) and is not redistributed in full in this repository.
- `data/appendix_b_sample.csv` provides the exact representative subset published in Appendix B of the thesis (covering unanimous cases and the rule-resolved coder disagreements), and `data/verified_thesis_tables.json` provides the exact Chapter 4 confusion matrices and paired McNemar counts needed to verify every statistical test and confidence interval reported in the thesis.
- Note on small-sample bounds: observing `0/36` missed damages yields an exact 95% Clopper–Pearson upper bound of `9.7%`, so operational deployment requires phased Human-in-the-Loop auditing (see [`docs/annotation_guideline.md`](docs/annotation_guideline.md)) rather than unmonitored full automation.

---

## Citation

If you reference this code, prompt rubric, or cost-sensitive evaluation framework, please cite:

```bibtex
@mastersthesis{karimi2026return,
  author  = {Karimi, Erfan},
  title   = {Predicting E-Commerce Return Disposition from Customer Reviews: A Comparative Evaluation of Generative AI, Human Annotation, and Legacy NLP},
  school  = {University of Rome ``Tor Vergata'', School of Economics},
  year    = {2026},
  type    = {Master of Science Thesis in Business Administration}
}
```
