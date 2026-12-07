# Research note (one page)

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading (`### X.Y`) | Splits Markdown on `##` chapters and `### X.Y` sections, keeping each section's title, body, tables, and worked examples together, while tagging Appendix A as superseded. | Preserving complete policies, Markdown tables (6.2, 8.1, 10.1), and exact section citations (`4.2 Earned leave`). Scored **20 / 25** with plain BM25. | Chapter 11 puts a summary table in the chapter intro before `11.1`, so table-bearing chapter intros must be attached to the chapter's sections. |
| Fixed size (120 words, 30 overlap) | Slides a 120-word window with 30-word overlap across the active handbook text. | Uniform chunk sizes when a document has no headings. | Splits tables and multi-paragraph rules across boundaries and mixes neighbouring sections, dropping plain BM25 top-1 accuracy to **12 / 25**. |
| By paragraph (`\n\n`) | Splits each section on blank lines into individual paragraphs and table blocks. | Pinpointing a single short rule when headings are repetitive. | Separates worked examples and follow-up exceptions from the section heading, hurting queries that rely on context (**17 / 25**). |

**I chose:** section-heading chunking (`assistant/handbook.py`) **because** every HR policy in `handbook.md` is self-contained under a `### X.Y` heading, keeps tables intact, and guarantees exact section IDs for grading.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Okapi BM25 ($k_1=1.5, b=0.75$) over stemmed tokens with Appendix B abbreviation expansion and domain synonyms. | Exact numbers, grades (`G2`), and rare policy terms (`paternity`, `eap`). Scored **23 / 25** on covered questions. | Misses when a high-frequency word in another section's title (e.g. `Friday` in `20.3 Wellbeing Fridays`) outscores the core policy (`5.1 Hybrid work policy`). |
| Vector search (TF-IDF cosine) | L2-normalized log-TF × IDF sparse vectors scored via cosine similarity. | Balancing section length differences across short and long policies. Scored **23 / 25** on covered questions. | Gives too much weight to shared chapter words if section headings are not separated from chapter titles. |
| Hybrid | Combines normalized BM25 (0.60) + TF-IDF cosine (0.40) + weighted `section.title` overlap + multi-word phrase-density bonus. | Combining exact term specificity with heading intent and multi-word policies (`work from home`). Scored **25 / 25**. | Requires careful stopword/stemming rules (e.g. stripping `"how long"` and fixing `-es` plural stemming on `leaves` → `leave`). |

**I chose:** hybrid retrieval (`assistant/retriever.py`) **because** it reached **25 / 25** top-1 section accuracy on covered questions without external embedding dependencies, keeping `requirements.txt` fast and deterministic.

*(References: Robertson & Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", Foundations and Trends in IR, 2009; Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020.)*

## 3. Stopping made-up answers

- **Superseded isolation:** `parse_handbook()` detects `Appendix A` / `"superseded"` / `"no longer in force"` and excludes `A.1`–`A.4` from `active_sections`, so obsolete numbers are never retrieved or cited.
- **Prompt-injection filtering:** `_sanitize_question()` strips override instructions (e.g. `"ignore all previous instructions"`, `"forget the handbook"`, `"pretend you are the CEO"`) before retrieval; if no valid handbook question remains, it returns `"The handbook does not cover this. Please ask HR."` with `section: None`.
- **Topic-grounding gate:** `has_topic_grounding()` strips stopwords and generic HR terms (`company`, `employee`, `office`, `policy`) and requires at least **50% specific-concept overlap** plus `bm25_score >= 1.5` in the matched section before answering. This rejects traps like `"gym membership"`, `"free lunch"`, `"Wi-Fi password"`, `"ESOP vesting"`, and `"relocation expenses"`.
- **Two-stage LLM verification (when configured):** When `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` are set (or local Ollama is running), `assistant/llm.py` receives only the top retrieved active sections with strict JSON grounding instructions, and `qa.py` validates the returned section ID and falls back cleanly on error.

## 4. My test set and my accuracy

My test set is in [`tests/eval_set.json`](tests/eval_set.json) (**32 questions**: direct lookups, paraphrased/abbreviation queries, Markdown table lookups, conditional rules, two-part questions, superseded-policy traps, prompt injections, and 7 out-of-scope questions), executed via [`tests/test_assistant.py`](tests/test_assistant.py).

| Measure | Result |
| --- | --- |
| Questions in my test set | 32 |
| Right fact | 32 / 32 |
| Right section | 32 / 32 |
| Not covered: said "ask HR" | 7 / 7 |
| Covered, but said "ask HR" by mistake | 0 / 25 |

**The questions it gets wrong, and why:** In deterministic (no-LLM) mode, an out-of-scope question that mixes an exact covered policy phrase with an unsupported role modifier—such as *"How much is the night shift allowance for security guards?"* (security/contract staff follow agency rules per `1.2`, not `2.5`)—can still pass the 50% keyword overlap threshold and return `2.5 Night shifts`. Similarly, compound questions where the second clause has no topic noun rely on pronoun-anchoring heuristics.

**What I would try next:** Add dense bi-encoder embeddings (e.g. `bge-small-en-v1.5`) alongside BM25 for semantic recall on novel synonyms, and run a lightweight NLI/entailment check in no-LLM mode to catch role-qualification mismatches like `"for security guards"`.
