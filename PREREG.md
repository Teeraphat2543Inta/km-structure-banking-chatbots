# Pre-registration: knowledge-base structure for banking chatbots

Written before any experiment in this repository was run. Taxonomy for Banking77 (`taxonomy_b77.json`) was written from intent names only, before any result existed.

## Question
For a customer-service assistant in finance, which way of structuring the knowledge base gives the best answer quality, safest abstention, and lowest maintenance cost: flat Q&A entries, or a multi-level (category -> intent -> answer) structure as used in large super-app assistants?

## Structures compared (same underlying knowledge: labelled example questions per answer)
- `flat_knn`: flat Q&A retrieval. Score of an entry = highest cosine similarity of the query to any of its example questions.
- `flat_cent`: flat entry-level retrieval. Score = cosine to the entry centroid.
- `flat_lr`: flat intent classifier (one output per entry).
- `hier_hard_lr`: two-stage routing, category classifier then entry classifier inside the chosen category.
- `hier_soft_lr`: p(category) x p(entry | category), argmax over all entries.
- `hier_knn`: category chosen by category centroid, entry chosen by flat_knn inside it.
Document-level RAG is reviewed in the literature but not evaluated: none of the public datasets has an answer-document corpus.

## Data
Banking77 (77 intents, CC BY 4.0; hierarchy: our 13-category curated taxonomy, a data-driven clustering, a random partition), CLINC150 (150 intents, 10 official domains, real out-of-scope test queries), HWU64 (64 intents, 18 official scenarios; not finance, used to test generality). Thai: a translated subset of Banking77, reported separately and labelled as translated.

## Protocol
- Knowledge-base size n in {1,2,5,10,20,all} example questions per entry (all capped at 100 for CLINC150 and HWU64). 20 random draws per setting.
- Features: TF-IDF word 1-2 grams plus character 2-5 grams, fitted on the knowledge-base examples only. No pretrained embedding is used because the sandbox cannot download model weights; a dense-embedding script is released and results are reported separately if run.
- Out-of-scope (OOS): Banking77 and HWU64, 10 and 8 entries per draw are withheld from the knowledge base and their test queries are OOS; CLINC150, the provided OOS test set.
- Abstention threshold: accept if score >= the 10th percentile of scores on up to 500 in-scope calibration queries that are not in the knowledge base.
- Mixed-stream utility: in-scope test plus OOS reweighted to a 15% OOS share. Auto-answer correct = +1, auto-answer wrong or any answer to OOS = -lambda (lambda in {1,3,10}), rejected = 0 (abstain-only) or +0.5 if the true entry is in the top-3 menu (menu; menu is within the predicted category for hierarchical hard routing, global otherwise).

## Hypotheses (directional, decided before running)
- H1 Full data, Banking77: flat_lr, hier_hard_lr and hier_soft_lr have top-1 accuracy within +-1 point of each other (equivalence margin).
- H2 Cold start (n <= 2): flat_knn or flat_cent beats flat_lr by at least 2 points top-1.
- H3 Error severity: given a wrong answer, category-correct rate is at least 5 points higher for hierarchical methods with the curated taxonomy than for flat_lr.
- H4 Taxonomy quality (Banking77, hier_hard_lr): curated >= clustered > random, and the random hierarchy is at least 3 points below flat_lr.
- H5 Error propagation: hier_hard_lr accuracy falls as the share of entries placed in a wrong category rises; it drops below flat_lr at or before 20% misplacement.
- H6 Abstention: AUROC (in-scope vs OOS) of hier_soft_lr is within +-0.02 of flat_lr; flat_knn has lower AUROC than flat_lr at full data.
- H7 Menu fallback: at lambda=3, the menu variant has higher mixed-stream utility than abstain-only for every method.
- H8 Maintenance: after adding 10 new entries with 5 examples each, flat_knn/flat_cent reach at least 70% accuracy on the new entries with no retraining and retraining flat_lr takes at least 10 times longer than indexing.

## Analysis plan
Per-draw paired differences between methods; 95% percentile bootstrap interval over draws; Holm correction across the eight confirmatory hypotheses. Results that contradict a hypothesis are reported as such. Everything not listed above is exploratory and labelled so. Code, taxonomy, raw per-draw CSVs and this file are published unchanged.
