# Pre-registration addendum E: chunking Thai financial documents for a knowledge base

Added on 7 Dec 2026, after Parts A to D had been launched and before any Part E code existed or ran. No Part E number had been seen. Parts A to D and their hypotheses H1 to H8 are unchanged (see PREREG.md). One change to Part D was made after a smoke test and is labelled post hoc there.

## Question
When a Thai finance or banking assistant builds its knowledge base from long documents rather than from Q&A pairs, how should the text be cut into units, how should Thai be tokenised for retrieval, and does a two-level (document, then section) structure help?

## Corpus and questions
- Corpus: 4,971 sections (มาตรา) of 36 Thai laws, taken from the `dump/lc_law.txt` file of the public NitiBench repository (vistec-ai/nitibench) that contains statute text. Statutes are not protected by copyright under the Thai Copyright Act, s. 7. The compiled file has no licence, so this repository does not redistribute it; `fetch_corpus.sh` downloads it from the source.
- Finance-relevant laws used for questions: Financial Institutions Business Act B.E. 2551, Securities and Exchange Act B.E. 2535, Digital Asset Businesses Emergency Decree B.E. 2561, Provident Fund Act B.E. 2530, Business Collateral Act B.E. 2558, Trust for Transactions in Capital Market Act B.E. 2550, Derivatives Act B.E. 2546. The other 29 laws stay in the index as distractors.
- Questions: 100, one per gold section. Sections were drawn at random (seed 2026; 20/20/15/10/10/10/15 per law; 180 to 650 characters; repealed, transitional and definition sections excluded). The questions were written in Thai by Claude (an AI assistant) after reading the drawn section, in one pass, with no check by a second annotator or a Thai-speaking lawyer. Many sections are near duplicates of each other (penalty clauses), so some questions carry a section number to be answerable. This is a synthetic benchmark and is reported as such. `questions.tsv` and `gold_sections.csv` are published before the run.

## Chunking strategies (all indexed over the same corpus)
- `sec`: one chunk per section (structure-aware; the text begins with the law name and section number).
- `sec_plain`: same, with the law-name and section-number header removed.
- `fix200`, `fix500`, `fix1000`, `fix2000`: fixed windows of N characters over the concatenated text of each law, no overlap. `fix500_ov`: 500 characters with 20% overlap.
- `para`: one chunk per paragraph (วรรค) of a section, each with the header prepended.
- `pack500`, `pack1000`: adjacent sections of a law packed greedily up to N characters.
- `parent_child`: children are the `para` chunks; the score of a section is the best score among its children; the section is returned.
- `hier_route`: score each law (best section score), keep the top 3 laws, then rank sections inside them.
A chunk is relevant to a question if its character span overlaps the gold section.

## Retrieval
Primary retriever (declared before running): BM25 (k1=1.2, b=0.75) over PyThaiNLP `newmm` tokens. Secondary: BM25 over character 3-grams; BM25 over whitespace tokens (no Thai segmentation); TF-IDF cosine over character 2 to 4-grams. A dense multilingual retriever is released as a script and reported separately if run.

## Metrics
Recall@1, 3, 5, 10 (any relevant chunk in the top k), MRR@10, and context cost: characters in the top 5 chunks. Per-question paired differences, 95% bootstrap interval over questions, Holm correction across E1 to E8 together with H1 to H8 only within this addendum (family of 8 plus the E5 second part).

## Hypotheses (primary retriever unless stated)
- E1 `sec` beats the best fixed-size window without overlap by at least 0.03 MRR@10 (best window chosen on the same data, which is conservative for `sec`).
- E2 Very small windows hurt: Recall@5 of `fix500` is higher than `fix200`.
- E3 The header helps: `sec` minus `sec_plain` is at least 0.02 MRR@10.
- E4 `parent_child` is not worse than `sec` by more than 0.02 MRR@10.
- E5 Tokenisation: BM25 over `newmm` and BM25 over character 3-grams are within 0.03 MRR@10 of each other, and both are at least 0.10 above whitespace tokens, on `sec`.
- E6 Overlap does not matter: `fix500_ov` minus `fix500` Recall@5 is within 0.02.
- E7 Efficiency: `sec` has fewer context characters in the top 5 than `fix1000`, while its Recall@5 is no more than 0.02 below `fix1000`.
- E8 Hierarchy: `hier_route` Recall@5 is within 0.03 of flat `sec`, and law-level Hit@3 is at least 0.90.

Everything else (per-law results, packing, other retrievers, error analysis) is exploratory. Results that contradict a hypothesis are reported as such.
