# Annotation Guideline, Calibration Rules, and Operational Routing Tables

This document reproduces the three-class physical disposition rubric, the two post-calibration decision rules, and the operational Human-in-the-Loop (HITL) handling tables from the MSc thesis:

> Karimi, E. (2026). *Predicting E-Commerce Return Disposition from Customer Reviews: A Comparative Evaluation of Generative AI, Human Annotation, and Legacy NLP*. Master of Science Thesis in Business Administration, School of Economics, University of Rome "Tor Vergata".

---

## 1. Three-Stage Human Annotation Protocol (Section 3.3)

The evaluation sample holds **360 reviews** from *Women's E-Commerce Clothing Reviews* (Nicapotato, 2018; 23,486 rows, 22,641 non-empty). Physical-condition terms appear in only 10.6% of all reviews (~17% among negative ones), so sampling oversampled 1–2 star and non-recommended items:

1. **Stage 1: Calibration Round (`n = 20`, excluded from Chapter 4 metrics).** Two coders labeled 20 reviews independently. They then discussed every case to surface implicit assumptions before main coding.
2. **Stage 2: Blind Independent Coding (`n = 340`).** Both coders labeled all 340 reviews into `Resellable`, `Minor Damage`, or `Severe Damage`. They worked blind to star ratings and recommendation flags to prevent circularity in Section 4.6. Pre-discussion agreement reached **94.41%** (**Cohen's κ = 0.69**, 95% bootstrap CI `[0.58, 0.79]`).
3. **Stage 3: Rule-Based Resolution (`19` cases).** Disagreements were settled using two calibration rules:
   - **Rule 1 (Functional Outcome Precedence):** Real-world functional impact beats literal defect keywords. Decorative *"pointelle 'holes'"* or a *"keyhole"* neckline counts as `Resellable`. An unwearable garment after one wash counts as `Severe Damage`, even with no tear.
   - **Rule 2 (Determinative Irreparability):** When a customer states that a defect cannot be fixed (e.g., *"small hole in the middle of the sleeve... can't fix it"*), label it `Severe Damage`.

The exact verbatim rubric supplied to both human coders and the zero-shot LLM classifier is stored in [`../prompts/system_prompt.txt`](../prompts/system_prompt.txt).

---

## 2. Suggested SME Handling Rules by Classifier Output (Table 5.1)

*Note: Table 5.1 and Table 5.2 are operational design implications derived from Chapter 4 error asymmetry and were not tested in a live warehouse pilot.*

| GenAI Output | Suggested Operational Handling | Empirical Basis in Main Sample (`N = 340`) |
| :--- | :--- | :--- |
| **Resellable** | Fast-track to restocking; periodic sample audit by staff; monitor missed-damage rate | `293` classified Resellable, `0` damaged (`0/36` missed damages; exact 95% upper bound `9.7%`) |
| **Minor Damage** | Route to repair/refurbishment queue; brief staff verification before action | `17` classified Minor Damage (`12` Minor, `2` Severe, `3` Resellable by human consensus) |
| **Severe Damage** | Mandatory human inspection before scrapping or recycling | `30` classified Severe Damage (`19` Severe, `3` Minor, `8` Resellable; prevents `27%` unnecessary disposal) |
| **Unclear / No Text** | Default to standard physical human inspection | Outside text-screening scope; named human owner retains final disposition authority |

---

## 3. Suggested Phased Human-in-the-Loop Rollout (Table 5.2)

| Phase | Operational Setup | Decision Authority | Gate Condition to Advance |
| :--- | :--- | :--- | :--- |
| **1. Shadow Mode** | LLM classifies incoming return text in background; staff inspect all items as usual and log both labels | Returns staff | Agreement with staff reaches human inter-rater baseline and missed-damage rate stays within firm threshold |
| **2. Assisted Routing** | Fast-track `Resellable` with random sample audit; route `Minor` / `Severe` flags to staff inspection | Staff assisted by LLM screening | Sample audits confirm stable missed-damage rate; staff overrides logged without penalty |
| **3. Steady State + Digital Andon** | Assisted routing plus aggregate SKU/supplier damage-rate spike alerts to purchasing & quality teams | Named returns manager | Ongoing audit of 5 KPIs and scheduled re-validation on a fixed benchmark set after any model update |
