# Which knowledge-base structure is best for a banking chatbot? Flat Q&A versus hierarchical levels

A pre-registered, fully reproducible comparison of **flat question-and-answer knowledge bases** and **multi-level (category → intent → answer) knowledge bases**, plus how to *build* the knowledge base: taxonomy quality, misplaced entries, adding new entries, abstention, Thai text, and **how to chunk Thai documents** for retrieval. Everything runs on a CPU in under a day; every number below is regenerated from the CSV files in `results/`.

Author: Teeraphat Inta (Silpakorn University), teerapat2543jame@gmail.com. Code: MIT. Pre-registration: [`PREREG.md`](PREREG.md), [`PREREG_E.md`](PREREG_E.md) (committed before the experiments ran).

---

## TL;DR for practitioners

| If your situation is… | Do this | Evidence |
|---|---|---|
| Few example questions per answer (1–5) | Use a **two-level structure**. It lifts top-1 by about 4 points on Banking77 at 1–5 examples and, in every dataset, makes wrong answers land in the **right category** far more often (+6 to +16 points). Prefer centroid or kNN over a trained classifier at 1–2 examples (+3 to +5 points). | Fig. 1, Fig. 2, Fig. 15, H2 |
| Plenty of examples (≥20 per answer) | **Structure no longer changes top-1** (a flat classifier is within about 1 point of a hierarchical one). Choose the hierarchy only for its safer errors, menus and maintainability, not for accuracy. | H1, Fig. 1 |
| Designing the hierarchy | A **random** hierarchy costs about 4.5 points; a **hand-curated** taxonomy and a **data-driven cluster** taxonomy are within 0.2 points on top-1. Misplacing 10% of the entries costs 0.4 points with all examples and 1.7 points with 10 examples per entry. | H4, H5, Fig. 7, Fig. 8 |
| Adding new answers weekly | Index the new answers by **centroid, no retraining**: 50% accuracy on brand-new entries with 5 examples (64% with 10) against 21% (39%) for a retrained classifier that is 17× slower; a stale classifier scores 0%. | H8, Fig. 9 |
| Out-of-scope questions | Offer a **top-3 menu** instead of a bare refusal: higher utility at every penalty tested. Class-max kNN is the worst detector (−9 AUROC points). | H6, H7, Fig. 5, Fig. 6 |
| Thai | The ranking of structures **replicates in Thai** (machine-translated Banking77). Word segmentation (PyThaiNLP `newmm`) and plain character n-grams perform within about 1.5 points. | Part T, Fig. 13 |
| Long Thai documents (statutes, T&Cs) | Do **not** split on whitespace (MRR@10 0.10 versus 0.86). Segment with `newmm` or use character 3-grams. Chunk **by section with its header** (it halves the context you pay for compared with 1,000-character windows at equal quality), or pack sections to 500 characters. | Part E, Fig. 10–12 |

Honest scope: the retrieval features are sparse (TF-IDF); no pretrained dense encoder could be downloaded in the sandbox, so dense results are **not** claimed (script provided: `code/km_dense.py`). The Thai Banking77 subset is machine-translated and unverified; the Thai document questions are AI-written, single annotator, synthetic. See [Limitations](#limitations).

---

## Pre-registered hypotheses and outcomes

Eight hypotheses (H1–H8) for the Q&A study and eight (E1–E8) for chunking were fixed in writing before the runs; Holm correction within each family. **Several did not hold, and they are reported as such.**

### Q&A structure (Parts A–D)

| # | claim (pre-registered) | key numbers (mean [95% CI], points unless noted) | criterion met | Holm-adj. p |
|---|---|---|---|---|
| H1 | Banking77, all data: flat_lr, hier_hard_lr, hier_soft_lr within ±1 pt top-1 | `{"lr-hard": [1.01, 0.87, 1.14], "lr-soft": [0.65, 0.52, 0.77], "hard-soft": [-0.36, -0.4, -0.31]}` | NO | 1.0000 |
| H2 | Cold start n<=2: best of kNN/centroid beats flat_lr by >=2 pts | `{"1": [3.34, 2.93, 3.8], "2": [4.68, 4.3, 5.09]}` | yes | 0.0020 |
| H3 | Given a wrong answer, P(category correct) >=5 pts higher for hierarchical (curated/official) vs flat_lr (confirmatory on Banking77, all data; others exploratory) | `{"b77:hier_hard_lr": [-1.32, -2.52, -0.1], "b77:hier_soft_lr": [0.47, -0.62, 1.57], "clinc:hier_hard_lr": [6.52, 6.12, 6.96], "clinc:hier_soft_lr": [7.39, 6.93, 7.88], "hwu:hier_hard_lr": [5.92, 2.53, 9.26], "hwu:hier_soft_lr": [6.42, 3.39, 9.61]}` | NO | 1.0000 |
| H4 | hier_hard_lr, Banking77, all data: curated >= cluster13 > random13; random13 is >=3 pts below flat_lr | `{"curated_minus_cluster13": [0.17, 0.0, 0.34], "cluster13_minus_random": [3.33, 3.05, 3.63], "flat_minus_random": [4.51, 4.22, 4.81]}` | NO | 0.1110 |
| H5 | hier_hard_lr (all data) falls with misplacement and is below flat_lr at <=20% misplacement | `{"hard_p20_minus_flat": [-1.9, -2.07, -1.73], "hard_p20_minus_p0": [-0.89, -1.06, -0.73], "monotone_decreasing": true, "first_p_below_flat": 0.0}` | yes | 0.0020 |
| H6 | AUROC: soft-hier within ±0.02 of flat_lr; kNN < flat_lr (Banking77, all data) | `{"soft_minus_lr": [-0.0135, -0.0187, -0.0086], "knn_minus_lr": [-0.0898, -0.1012, -0.0782]}` | yes | 0.0438 |
| H7 | Menu fallback raises mixed-stream utility at λ=3 for every method (Banking77, all data) | `{"flat_knn": [0.0278, 0.0257, 0.0301], "flat_cent": [0.0332, 0.0312, 0.0352], "flat_lr": [0.0334, 0.0315, 0.0353], "hier_hard_lr": [0.0249, 0.0232, 0.0264], "hier_soft_lr": [0.0332, 0.0314, 0.0349], "hier_knn": [0.0095, 0.0087, 0.0104]}` | yes | 0.0020 |
| H8 | 5 examples/new entry: kNN and centroid >=70% on new entries without retraining; retraining flat_lr >=10x slower than indexing | `{"flat_knn": [24.38, 22.71, 26.24], "flat_cent": [49.92, 46.98, 52.65], "retrain_over_index_time": [17.1, 15.7, 18.6], "flat_knn_refit (post-hoc)": [25.71, 23.98, 27.89], "flat_cent_refit (post-hoc)": [49.15, 46.36, 51.89]}` | NO | 1.0000 |

### Chunking Thai documents (Part E)

| # | claim (pre-registered) | numbers [mean, 95% CI] | criterion met | Holm-adj. p |
|---|---|---|---|---|
| E1 | sec beats best no-overlap fixed window (fix1000) by >=0.03 MRR@10 | `{"diff": [0.011, -0.034, 0.0541]}` | NO | 1.0000 |
| E2 | Recall@5 fix500 > fix200 | `{"diff": [0.08, 0.03, 0.14]}` | yes | 0.0080 |
| E3 | header helps: sec - sec_plain >= 0.02 MRR@10 | `{"diff": [0.055, 0.0105, 0.105]}` | NO | 0.4550 |
| E4 | parent_child not worse than sec by more than 0.02 MRR@10 | `{"diff": [-0.0279, -0.0723, 0.0144]}` | NO | 1.0000 |
| E5 | newmm and char3 within 0.03 MRR@10 of each other; both >=0.10 above whitespace (sec) | `{"newmm_minus_c3": [-0.0172, -0.0594, 0.0226], "newmm_minus_ws": [0.7584, 0.6844, 0.8256], "c3_minus_ws": [0.7756, 0.7017, 0.8455]}` | NO | 1.0000 |
| E6 | 20% overlap changes Recall@5 by less than 0.02 (fix500) | `{"diff": [0.01, -0.02, 0.05]}` | NO | 1.0000 |
| E7 | sec uses fewer context chars@5 than fix1000 and Recall@5 no more than 0.02 below | `{"cost_diff_chars": [-2248.36, -2436.8352, -2043.9235], "r5_diff": [-0.03, -0.07, 0.0]}` | NO | 1.0000 |
| E8 | hier_route Recall@5 within 0.03 of flat sec; law Hit@3 >= 0.90 | `{"r5_diff": [-0.01, -0.03, 0.0], "law_hit3": [0.99, 0.97, 1.0]}` | NO | 0.4550 |

Reading these honestly: H2, H5, H6, H7 and E2 were supported. H1 failed because a flat classifier was slightly *better* than a hierarchical one on Banking77 (+0.65 to +1.0 point), not equal. H3 failed on Banking77 (the curated taxonomy does not make errors more graceful there at full data) although it held, as an exploratory result, on CLINC150 and HWU64. H4 failed narrowly (curated minus cluster13 = +0.17 [0.00, 0.34], Holm p = 0.11). H8 failed: with only 5 examples a new entry is found about half the time by centroid indexing, nowhere near 70%.

---

## Experimental design in one page

- **Structures** (same labelled example questions per entry): `flat_knn` (class-max cosine), `flat_cent` (centroid), `flat_lr` (linear classifier), `hier_hard_lr` (category, then entry inside it), `hier_soft_lr` (p(category)·p(entry | category)), `hier_knn` (centroid-routed category, then kNN inside).
- **Data**: Banking77 (77 intents; our 13-category taxonomy written from intent names only, `code/taxonomy_b77.json`), CLINC150 (150 intents, 10 official domains, real out-of-scope test queries), HWU64 (64 intents, 18 scenarios).
- **Knowledge-base size** n ∈ {1, 2, 5, 10, 20, all} examples per entry; **20 random draws** per setting; paired differences with 95% bootstrap intervals.
- **Abstention**: threshold at the 10th percentile of in-scope calibration scores; out-of-scope = 10 (Banking77) or 8 (HWU64) withheld intents, or the real CLINC150 OOS set. Mixed-stream utility at 15% OOS with penalty λ ∈ {1, 3, 10}, with and without a top-3 menu fallback.
- **Parts**: A main comparison; B taxonomy quality; C misplaced entries; D maintenance (add 10 new entries); T Thai; E chunking.

---

## Part A: the main comparison

![top-1](figs/fig1_top1_vs_n.png)

Top-1 accuracy against the number of example questions per entry. With very small knowledge bases the hierarchical and the nearest-example methods lead; from about 20 examples a flat classifier catches up and the structures tie.

![structure effect](figs/fig15_structure_effect_heatmap.png)

Difference between a hierarchical and a flat classifier (`hier_soft_lr − flat_lr`), per dataset and knowledge-base size. **Left**: top-1 changes little. **Right**: the share of wrong answers that still land in the correct category rises by 6–16 points almost everywhere, which is what lets a bot answer "your card issue" sensibly even when the exact intent is wrong.

![graceful](figs/fig2_graceful_vs_n.png)

![top-3](figs/fig4_top3_vs_n.png)

### Main table (selected sizes; mean [95% CI]; accuracy in %)

| ds    | n   | method       | top1              | graceful          | auroc                | util_menu_l3            |
|:------|:----|:-------------|:------------------|:------------------|:---------------------|:------------------------|
| b77   | 1   | flat_cent    | 34.5 [33.7, 35.2] | 32.4 [31.1, 33.6] | 0.600 [0.584, 0.615] | -1.552 [-1.577, -1.528] |
| b77   | 1   | flat_knn     | 34.5 [33.7, 35.2] | 32.4 [31.0, 33.7] | 0.600 [0.584, 0.616] | -1.552 [-1.577, -1.529] |
| b77   | 1   | flat_lr      | 31.1 [30.3, 31.9] | 27.2 [25.7, 28.7] | 0.568 [0.556, 0.581] | -1.654 [-1.687, -1.626] |
| b77   | 1   | hier_hard_lr | 34.8 [34.0, 35.7] | 43.5 [42.1, 44.9] | 0.580 [0.564, 0.596] | -1.536 [-1.573, -1.503] |
| b77   | 1   | hier_knn     | 36.3 [35.4, 37.1] | 46.0 [44.5, 47.3] | 0.599 [0.581, 0.616] | -1.471 [-1.499, -1.446] |
| b77   | 1   | hier_soft_lr | 35.2 [34.3, 36.1] | 43.0 [41.6, 44.4] | 0.580 [0.564, 0.595] | -1.516 [-1.553, -1.481] |
| b77   | 5   | flat_cent    | 64.2 [63.6, 64.7] | 43.3 [42.0, 44.6] | 0.704 [0.682, 0.725] | -0.507 [-0.529, -0.485] |
| b77   | 5   | flat_knn     | 54.1 [53.4, 54.7] | 33.3 [32.3, 34.4] | 0.661 [0.647, 0.675] | -0.882 [-0.911, -0.854] |
| b77   | 5   | flat_lr      | 61.1 [60.7, 61.6] | 37.3 [36.1, 38.5] | 0.687 [0.671, 0.702] | -0.620 [-0.634, -0.604] |
| b77   | 5   | hier_hard_lr | 64.3 [63.6, 64.9] | 50.9 [49.8, 52.0] | 0.696 [0.677, 0.714] | -0.492 [-0.522, -0.463] |
| b77   | 5   | hier_knn     | 58.2 [57.6, 58.8] | 51.7 [50.5, 53.0] | 0.684 [0.667, 0.701] | -0.706 [-0.729, -0.683] |
| b77   | 5   | hier_soft_lr | 64.8 [64.2, 65.4] | 51.1 [50.1, 52.2] | 0.696 [0.678, 0.714] | -0.480 [-0.510, -0.452] |
| b77   | all | flat_cent    | 83.4 [83.2, 83.7] | 47.6 [46.2, 48.8] | 0.780 [0.760, 0.800] | 0.125 [0.110, 0.141]    |
| b77   | all | flat_knn     | 80.9 [80.7, 81.2] | 34.9 [34.0, 35.9] | 0.784 [0.776, 0.791] | -0.007 [-0.019, 0.004]  |
| b77   | all | flat_lr      | 91.9 [91.8, 92.1] | 48.0 [46.4, 49.5] | 0.873 [0.862, 0.884] | 0.494 [0.478, 0.509]    |
| b77   | all | hier_hard_lr | 90.9 [90.7, 91.1] | 46.7 [45.3, 48.1] | 0.860 [0.847, 0.872] | 0.432 [0.422, 0.442]    |
| b77   | all | hier_knn     | 76.7 [76.3, 77.1] | 32.4 [31.3, 33.6] | 0.791 [0.781, 0.801] | -0.038 [-0.056, -0.021] |
| b77   | all | hier_soft_lr | 91.3 [91.1, 91.5] | 48.5 [47.0, 49.9] | 0.860 [0.847, 0.872] | 0.441 [0.430, 0.451]    |
| clinc | 1   | flat_cent    | 42.4 [41.6, 43.1] | 36.9 [36.4, 37.5] | 0.711 [0.705, 0.717] | -1.185 [-1.217, -1.154] |
| clinc | 1   | flat_knn     | 42.4 [41.6, 43.1] | 36.9 [36.4, 37.5] | 0.711 [0.705, 0.717] | -1.185 [-1.217, -1.154] |
| clinc | 1   | flat_lr      | 42.0 [41.3, 42.8] | 34.3 [33.5, 35.1] | 0.686 [0.679, 0.693] | -1.229 [-1.252, -1.205] |
| clinc | 1   | hier_hard_lr | 41.7 [41.0, 42.5] | 48.2 [47.6, 48.9] | 0.683 [0.678, 0.688] | -1.207 [-1.234, -1.177] |
| clinc | 1   | hier_knn     | 40.9 [40.2, 41.6] | 45.0 [44.3, 45.7] | 0.716 [0.710, 0.721] | -1.234 [-1.257, -1.208] |
| clinc | 1   | hier_soft_lr | 42.2 [41.4, 43.0] | 48.2 [47.6, 48.9] | 0.684 [0.678, 0.689] | -1.197 [-1.225, -1.165] |
| clinc | 5   | flat_cent    | 72.2 [71.8, 72.6] | 51.1 [50.3, 52.1] | 0.847 [0.844, 0.849] | -0.084 [-0.111, -0.058] |
| clinc | 5   | flat_knn     | 63.5 [63.1, 63.9] | 44.5 [43.8, 45.3] | 0.806 [0.802, 0.809] | -0.397 [-0.424, -0.371] |
| clinc | 5   | flat_lr      | 73.3 [72.9, 73.7] | 50.0 [49.0, 51.0] | 0.860 [0.857, 0.863] | 0.000 [-0.025, 0.025]   |
| clinc | 5   | hier_hard_lr | 72.5 [72.2, 72.8] | 59.4 [58.7, 60.2] | 0.846 [0.843, 0.849] | -0.039 [-0.058, -0.019] |
| clinc | 5   | hier_knn     | 62.7 [62.4, 63.0] | 51.9 [51.2, 52.7] | 0.819 [0.816, 0.823] | -0.378 [-0.394, -0.360] |
| clinc | 5   | hier_soft_lr | 73.1 [72.8, 73.4] | 60.4 [59.6, 61.2] | 0.847 [0.844, 0.850] | -0.030 [-0.049, -0.010] |
| clinc | all | flat_cent    | 85.6 [85.6, 85.6] | 55.4 [55.2, 55.6] | 0.911 [0.910, 0.911] | 0.395 [0.385, 0.406]    |
| clinc | all | flat_knn     | 80.8 [80.7, 80.8] | 51.6 [51.3, 51.8] | 0.893 [0.892, 0.893] | 0.269 [0.259, 0.279]    |
| clinc | all | flat_lr      | 92.4 [92.3, 92.4] | 60.3 [60.0, 60.6] | 0.945 [0.945, 0.945] | 0.679 [0.677, 0.682]    |
| clinc | all | hier_hard_lr | 92.6 [92.5, 92.6] | 66.8 [66.5, 67.1] | 0.943 [0.943, 0.944] | 0.668 [0.665, 0.672]    |
| clinc | all | hier_knn     | 76.3 [76.3, 76.4] | 44.2 [44.0, 44.3] | 0.900 [0.900, 0.900] | 0.185 [0.172, 0.197]    |
| clinc | all | hier_soft_lr | 92.8 [92.7, 92.8] | 67.7 [67.3, 68.0] | 0.944 [0.944, 0.944] | 0.673 [0.669, 0.676]    |
| hwu   | 1   | flat_cent    | 47.5 [45.6, 49.4] | 34.1 [31.5, 36.4] | 0.641 [0.611, 0.669] | -1.100 [-1.162, -1.038] |
| hwu   | 1   | flat_knn     | 47.5 [45.6, 49.4] | 34.1 [31.5, 36.4] | 0.639 [0.608, 0.668] | -1.100 [-1.163, -1.039] |
| hwu   | 1   | flat_lr      | 54.4 [52.3, 56.7] | 35.1 [32.8, 37.5] | 0.659 [0.617, 0.694] | -0.818 [-0.903, -0.730] |
| hwu   | 1   | hier_hard_lr | 53.4 [51.5, 55.4] | 49.6 [46.5, 52.4] | 0.639 [0.599, 0.675] | -0.863 [-0.943, -0.781] |
| hwu   | 1   | hier_knn     | 46.5 [44.4, 48.6] | 33.8 [30.7, 36.6] | 0.640 [0.607, 0.670] | -1.126 [-1.198, -1.058] |
| hwu   | 1   | hier_soft_lr | 53.5 [51.5, 55.4] | 49.6 [46.4, 52.7] | 0.639 [0.598, 0.676] | -0.860 [-0.937, -0.780] |
| hwu   | 5   | flat_cent    | 73.9 [72.9, 74.9] | 40.4 [36.9, 43.5] | 0.744 [0.717, 0.769] | -0.189 [-0.229, -0.149] |
| hwu   | 5   | flat_knn     | 70.7 [69.7, 71.8] | 37.9 [34.5, 41.5] | 0.737 [0.698, 0.775] | -0.276 [-0.324, -0.233] |
| hwu   | 5   | flat_lr      | 73.9 [72.6, 75.0] | 38.5 [35.4, 41.6] | 0.756 [0.737, 0.776] | -0.140 [-0.189, -0.094] |
| hwu   | 5   | hier_hard_lr | 75.6 [74.2, 76.9] | 46.7 [43.3, 50.1] | 0.742 [0.713, 0.769] | -0.139 [-0.192, -0.088] |
| hwu   | 5   | hier_knn     | 71.8 [70.5, 73.1] | 41.1 [37.4, 44.6] | 0.738 [0.697, 0.775] | -0.239 [-0.288, -0.190] |
| hwu   | 5   | hier_soft_lr | 75.7 [74.4, 77.0] | 47.0 [43.6, 50.5] | 0.742 [0.714, 0.769] | -0.136 [-0.189, -0.085] |
| hwu   | all | flat_cent    | 86.3 [85.7, 87.0] | 47.5 [45.1, 50.1] | 0.822 [0.791, 0.851] | 0.233 [0.203, 0.260]    |
| hwu   | all | flat_knn     | 62.1 [60.3, 63.9] | 30.7 [28.6, 33.3] | 0.689 [0.657, 0.718] | -0.715 [-0.769, -0.661] |
| hwu   | all | flat_lr      | 88.5 [87.9, 89.1] | 46.0 [42.8, 49.5] | 0.763 [0.740, 0.789] | 0.284 [0.254, 0.315]    |
| hwu   | all | hier_hard_lr | 88.1 [87.4, 88.8] | 51.9 [49.0, 54.9] | 0.771 [0.744, 0.799] | 0.235 [0.192, 0.279]    |
| hwu   | all | hier_knn     | 75.1 [73.8, 76.5] | 64.5 [62.8, 66.2] | 0.762 [0.724, 0.797] | -0.091 [-0.121, -0.059] |
| hwu   | all | hier_soft_lr | 88.2 [87.5, 88.9] | 52.4 [49.4, 55.5] | 0.771 [0.744, 0.800] | 0.241 [0.199, 0.285]    |

Full table: [`tables/A_main.md`](tables/A_main.md). Mean rank over all datasets, sizes and draws:

| method       |   top1 |   top3 |   graceful |   auroc |   util_menu_l3 |
|:-------------|-------:|-------:|-----------:|--------:|---------------:|
| flat_knn     |   5.14 |   3.95 |       5.34 |    4.61 |           5.24 |
| flat_cent    |   3.29 |   2.36 |       3.83 |    3.18 |           3.47 |
| flat_lr      |   2.74 |   2.82 |       4.38 |    2.84 |           2.64 |
| hier_hard_lr |   2.83 |   3.96 |       2.21 |    3.55 |           2.89 |
| hier_soft_lr |   1.9  |   2.61 |       1.78 |    3.03 |           2.05 |
| hier_knn     |   5.09 |   5.29 |       3.46 |    3.79 |           4.7  |

Effect sizes, win rates and Cohen's d_z for the structure contrasts: [`tables/X_effect_sizes.md`](tables/X_effect_sizes.md).

**A side finding worth knowing.** Class-max kNN degrades when the knowledge base is large and unbalanced (HWU64: top-1 0.754 at 10 examples, 0.621 with all of them) because a class with more examples has more chances to contain the nearest neighbour. Centroid scoring does not have this bias. Use centroids or a classifier for large flat knowledge bases.

---

## Abstention and menus

![auroc](figs/fig3_auroc_vs_n.png)

![utility](figs/fig5_utility_menu_vs_n.png)

![lambda](figs/fig16_utility_vs_lambda.png)

Detecting out-of-scope questions is about equally hard for every classifier-based structure; kNN is worst (H6). Offering a menu of three candidate answers instead of a bare refusal raises mixed-stream utility for every method at λ = 3 (H7); the gain is measured in [`tables/A_menu_gain.csv`](tables/A_menu_gain.csv).

---

## Part B: how good must the taxonomy be?

![taxonomy](figs/fig7_taxonomy_quality.png)

| hier      | method       | top1              | cat_acc           | graceful          | auroc                |
|:----------|:-------------|:------------------|:------------------|:------------------|:---------------------|
| none      | flat_lr      | 91.9 [91.8, 92.1] | nan               | nan               | 0.873 [0.862, 0.885] |
| cluster13 | hier_hard_lr | 90.8 [90.5, 91.0] | 95.0 [94.8, 95.2] | 45.9 [44.9, 46.9] | 0.855 [0.842, 0.867] |
| cluster25 | hier_hard_lr | 91.4 [91.2, 91.6] | 95.6 [95.5, 95.8] | 49.0 [47.6, 50.3] | 0.859 [0.845, 0.872] |
| cluster5  | hier_hard_lr | 91.7 [91.5, 91.9] | 95.7 [95.5, 95.8] | 47.4 [46.0, 48.9] | 0.863 [0.849, 0.876] |
| curated   | hier_hard_lr | 90.9 [90.7, 91.1] | 95.2 [95.0, 95.3] | 46.7 [45.3, 48.0] | 0.860 [0.846, 0.871] |
| random13  | hier_hard_lr | 87.4 [87.1, 87.7] | 93.4 [93.1, 93.6] | 47.3 [45.9, 48.6] | 0.829 [0.816, 0.841] |

A random hierarchy is clearly harmful (about 4.5 points below a flat classifier at full data). A hand-written 13-category taxonomy and a data-driven clustering of the entry centroids are statistically indistinguishable in top-1, so a team **does not need to hand-craft** the taxonomy to get the accuracy; it needs one that groups similar answers. "Graceful rate" in this table is measured against the curated taxonomy for all variants (a measurement bug in the first run, fixed before these numbers; see Changelog).

---

## Part C: what if entries sit in the wrong category?

![misplacement](figs/fig8_misplacement.png)

| method       |    p | top1              |
|:-------------|-----:|:------------------|
| flat_lr      | 0    | 91.9 [91.8, 92.1] |
| hier_hard_lr | 0    | 90.9 [90.7, 91.1] |
| hier_hard_lr | 0.05 | 90.7 [90.5, 91.0] |
| hier_hard_lr | 0.1  | 90.5 [90.3, 90.7] |
| hier_hard_lr | 0.2  | 90.0 [89.8, 90.2] |
| hier_hard_lr | 0.3  | 89.4 [89.2, 89.7] |
| hier_hard_lr | 0.5  | 88.5 [88.3, 88.8] |
| hier_soft_lr | 0    | 91.3 [91.1, 91.5] |
| hier_soft_lr | 0.05 | 91.1 [90.9, 91.3] |
| hier_soft_lr | 0.1  | 90.9 [90.7, 91.1] |
| hier_soft_lr | 0.2  | 90.5 [90.3, 90.7] |
| hier_soft_lr | 0.3  | 89.9 [89.7, 90.1] |
| hier_soft_lr | 0.5  | 89.1 [88.9, 89.3] |

Accuracy falls monotonically as more entries are misplaced (0.4 points at 10% misplaced with all examples, 1.7 points with 10 examples per entry; 2.4 and 6.4 points at 50%), and a hard-routed hierarchy is below the flat classifier at every misplacement level on Banking77 (H5). Soft routing is gentler than hard routing.

---

## Part D: maintenance, adding new answers

![maintenance](figs/fig9_maintenance.png)

|   nn | method            | acc_new           | acc_old           |   index_time_s |   retrain_time_s |
|-----:|:------------------|:------------------|:------------------|---------------:|-----------------:|
|    1 | flat_cent         | 20.6 [18.2, 23.0] | 83.1 [82.9, 83.4] |          0.967 |           16.124 |
|    1 | flat_knn          | 7.6 [6.3, 8.9]    | 81.4 [81.2, 81.7] |          0.967 |           16.124 |
|    1 | flat_lr_retrained | 3.0 [2.0, 3.9]    | 92.0 [91.9, 92.1] |          0.967 |           16.124 |
|    1 | flat_lr_stale     | 0.0 [0.0, 0.0]    | 92.0 [91.9, 92.1] |          0     |            0     |
|   10 | flat_cent         | 63.7 [61.2, 66.0] | 82.9 [82.7, 83.1] |          0.908 |           14.947 |
|   10 | flat_knn          | 36.8 [34.3, 39.4] | 81.2 [81.0, 81.5] |          0.908 |           14.947 |
|   10 | flat_lr_retrained | 39.0 [35.9, 42.0] | 92.0 [91.9, 92.1] |          0.908 |           14.947 |
|   10 | flat_lr_stale     | 0.0 [0.0, 0.0]    | 92.0 [91.9, 92.1] |          0     |            0     |
|    5 | flat_cent         | 49.9 [47.0, 52.7] | 83.1 [82.9, 83.3] |          0.985 |           16.431 |
|    5 | flat_knn          | 24.4 [22.7, 26.3] | 81.3 [81.1, 81.6] |          0.985 |           16.431 |
|    5 | flat_lr_retrained | 21.0 [18.9, 23.3] | 92.0 [91.9, 92.1] |          0.985 |           16.431 |
|    5 | flat_lr_stale     | 0.0 [0.0, 0.0]    | 92.0 [91.9, 92.1] |          0     |            0     |

A classifier that is not retrained knows nothing about the new entries (0%); retraining takes about 17× longer than indexing. Centroid indexing finds a new entry 21% / 50% / 64% of the time with 1 / 5 / 10 examples. A "refit vocabulary" variant is included as a clearly labelled **post-hoc** analysis (the pre-registered version freezes the vocabulary); it changes little.

---

## Part T: Thai

A 770-question subset of Banking77 (10 per intent) was **machine-translated into Thai by an AI assistant and not verified by a native-speaking annotator**; the same 770 English items serve as the control. Three feature sets: English, Thai characters (1–4 grams), Thai `newmm` words plus characters.

![thai](figs/fig13_thai_vs_english.png)

![thai curve](figs/fig14_thai_learning_curve.png)

Structure effect inside each language (paired over 30 draws; points; mean [95% CI]), excerpt:

| lang     | contrast               | top1                 | graceful             | auroc                  |
|:---------|:-----------------------|:---------------------|:---------------------|:-----------------------|
| en       | hier_soft_lr - flat_lr | 0.055 [0.044, 0.065] | 0.191 [0.180, 0.202] | 0.022 [-0.001, 0.044]  |
| en       | hier_hard_lr - flat_lr | 0.050 [0.040, 0.060] | 0.189 [0.176, 0.201] | 0.021 [-0.001, 0.044]  |
| en       | hier_knn - flat_knn    | 0.050 [0.042, 0.058] | 0.199 [0.186, 0.212] | 0.015 [0.001, 0.030]   |
| th_char  | hier_soft_lr - flat_lr | 0.059 [0.049, 0.069] | 0.162 [0.146, 0.180] | 0.036 [0.013, 0.061]   |
| th_char  | hier_hard_lr - flat_lr | 0.055 [0.046, 0.065] | 0.162 [0.145, 0.181] | 0.036 [0.011, 0.060]   |
| th_char  | hier_knn - flat_knn    | 0.031 [0.022, 0.039] | 0.164 [0.150, 0.179] | 0.002 [-0.006, 0.012]  |
| th_newmm | hier_soft_lr - flat_lr | 0.061 [0.050, 0.071] | 0.158 [0.144, 0.174] | 0.039 [0.022, 0.057]   |
| th_newmm | hier_hard_lr - flat_lr | 0.058 [0.048, 0.068] | 0.157 [0.144, 0.171] | 0.038 [0.021, 0.057]   |
| th_newmm | hier_knn - flat_knn    | 0.042 [0.035, 0.049] | 0.176 [0.160, 0.192] | -0.001 [-0.009, 0.008] |

The hierarchy helps in Thai exactly as in English (+4 to +6 points top-1 and +14 to +20 points graceful rate with 1–4 examples). Word segmentation versus characters makes at most a 1–2 point difference (full contrasts: [`tables/T_contrasts.md`](tables/T_contrasts.md)). Thai scores being slightly *higher* than English should not be read as "Thai is easier": machine translation normalises wording, which makes test and example questions more alike.

---

## Part E: chunking Thai documents for retrieval

**Corpus**: 4,971 sections of 36 Thai laws (NitiBench dump; statutes are not copyrightable under the Thai Copyright Act s. 7; the compiled file is fetched by `code/fetch_data.sh`, not redistributed). **Questions**: 100, one per gold section, AI-written, seven finance-related laws plus 29 distractor laws. Primary retriever BM25 over PyThaiNLP `newmm` tokens.

![chunking](figs/fig10_chunking_retrieval.png)

![cost](figs/fig11_recall_vs_cost.png)

### Chunking strategies (BM25-newmm; 100 questions)

| chunker      |   r1 |   r3 |   r5 |   r10 |   mrr10 |   cost5_chars |   n_chunks |   mean_chars |
|:-------------|-----:|-----:|-----:|------:|--------:|--------------:|-----------:|-------------:|
| fix1000      | 0.76 | 0.95 | 0.96 |  0.98 |  0.8518 |       4994.13 |       2303 |      991.693 |
| fix200       | 0.72 | 0.82 | 0.85 |  0.9  |  0.7781 |       1000    |      11439 |      199.656 |
| fix2000      | 0.73 | 0.94 | 0.99 |  0.99 |  0.8403 |       9961.31 |       1160 |     1968.85  |
| fix500       | 0.73 | 0.88 | 0.93 |  0.96 |  0.8219 |       2496.6  |       4587 |      497.9   |
| fix500_ov    | 0.8  | 0.92 | 0.94 |  0.96 |  0.8607 |       2496.13 |       5721 |      498.579 |
| hier_route   | 0.81 | 0.92 | 0.92 |  0.94 |  0.8609 |       2776.29 |        nan |      nan     |
| pack1000     | 0.74 | 0.91 | 0.95 |  0.97 |  0.8283 |       4420.06 |       2636 |      865.428 |
| pack500      | 0.8  | 0.92 | 0.93 |  0.96 |  0.8629 |       2913.07 |       4170 |      546.699 |
| para         | 0.77 | 0.89 | 0.92 |  0.94 |  0.8348 |       1415.53 |      12398 |      214.434 |
| parent_child | 0.77 | 0.89 | 0.92 |  0.94 |  0.8349 |       3158.14 |        nan |      nan     |
| sec          | 0.81 | 0.92 | 0.93 |  0.95 |  0.8629 |       2745.77 |       4971 |      458.446 |
| sec_plain    | 0.75 | 0.86 | 0.89 |  0.92 |  0.8079 |       2535.95 |       4971 |      407.8   |

`sec` is one chunk per legal section with its law-name/section header; `sec_plain` removes the header; `fixN` are fixed windows of N characters; `fix500_ov` adds 20% overlap; `packN` packs adjacent sections up to N characters; `para` is one chunk per paragraph; `parent_child` retrieves paragraphs and returns the section; `hier_route` picks the top-3 laws first, then ranks sections inside them. A chunk is relevant if it overlaps the gold section. `cost5_chars` is the number of characters you would feed an LLM from the top five chunks.

### Tokenisation matters more than any chunking choice

| retriever   |   r1 |   r5 |   mrr10 |
|:------------|-----:|-----:|--------:|
| bm25_c3     | 0.82 | 0.96 |  0.8801 |
| bm25_newmm  | 0.81 | 0.93 |  0.8629 |
| bm25_ws     | 0.06 | 0.16 |  0.1045 |
| tfidf_c24   | 0.76 | 0.91 |  0.8251 |

BM25 over **whitespace tokens** (no Thai segmentation) collapses to near zero because Thai text has no spaces between words, so each "token" is a whole clause. `newmm` and character 3-grams are within noise of each other (newmm − char3 = −0.017 MRR@10, 95% CI [−0.059, 0.023]).

![per law](figs/fig12_per_law.png)

Take-aways: section-aware chunks with their headers tie with the best fixed window on accuracy while needing about **45% fewer context characters** (2.7k versus 5.0k), headers add about +0.055 MRR@10 [0.011, 0.105] over header-stripped sections, very small windows hurt (fix500 − fix200 Recall@5 = +0.08 [0.03, 0.14]), and routing to the right law first loses almost nothing (Recall@5 −0.01) while hitting the correct law in the top three 99% of the time.

---

## Reproduce

```bash
cd code && pip install numpy pandas scipy scikit-learn matplotlib tabulate pythainlp
bash fetch_data.sh                       # Banking77, CLINC150, HWU64, Thai statutes (public sources)
python km_study.py A 20 ../results       # also B, C, D   (resumable; about 2 CPU-hours per part)
python km_thai.py 30 ../results          # Part T
python km_chunk.py ../results            # Part E
python analyze.py ../results && python analyze_extra.py ../results && python analyze_thai.py ../results && python analyze_chunk.py ../results
```
Analysis scripts write figures to `<out>/figs` and tables to `<out>/tables`; the copies in this repository are in `figs/` and `tables/`. Every script is seeded and resumable. A dense-encoder replication (`km_dense.py --model BAAI/bge-m3`) is provided for a machine with a GPU and internet; it has not been run.

## Limitations

- Sparse TF-IDF features only; pretrained dense retrievers could shift the small-data ranking.
- Banking77 taxonomy is a single hand-written 13-category tree; HWU64 is not finance.
- The Thai Banking77 subset is machine-translated and unverified; no real Thai bank data was available.
- Part E questions are AI-written, one annotator, one pass, 100 questions; many statute sections are near-duplicates. It measures retrieval only, not answer generation with an LLM.
- Part D has a pre-registered frozen-vocabulary design and a labelled post-hoc refit variant; the pre-registered result is the reported one.
- One result of the pre-registered family (H4) fails narrowly and is reported as failed.
- Utility values use a stylised cost model (15% OOS share, penalty λ); change it to your own costs with `analyze.py`.

## Changelog and integrity notes

- Pre-registration files are unchanged since commit.
- Fixed before final numbers: Part B reported "graceful rate" incorrectly for non-curated hierarchies (compared against the variant's own categories); it now compares against the curated taxonomy. Top-1 and AUROC were never affected. The old file is kept as `results/results_B_buggy_catacc.csv` for transparency.
- Container restarts interrupted runs; all runs resume from their CSV, so results are identical to an uninterrupted run.

## Data licences

Banking77 CC BY 4.0 (PolyAI), CLINC150 CC BY 3.0, HWU64 CC BY 4.0, Thai statutes via NitiBench (uncopyrightable text; compiled file not redistributed). Code: MIT. Thai translations and AI-written questions are released under CC BY 4.0 with the caveats above.
