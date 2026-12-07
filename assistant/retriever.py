"""BM25, TF-IDF vector, and hybrid section retrieval for the HR handbook."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .handbook import HandbookIndexData, Section

STOPWORDS = frozenset({
    "a", "an", "and", "any", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "done", "each", "either", "every", "for",
    "from", "get", "gets", "got", "had", "has", "have", "having", "he", "her", "here",
    "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
    "many", "may", "me", "might", "more", "most", "much", "must", "my", "need", "no",
    "not", "of", "on", "one", "only", "or", "other", "our", "out", "over", "own",
    "per", "please", "shall", "she", "should", "so", "some", "such", "tell", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "us", "very", "was", "we", "were",
    "what", "when", "where", "which", "who", "whom", "whose", "why", "will", "with",
    "within", "without", "would", "you", "your", "yours",
})

# High-frequency domain terms that appear in many sections and should not alone
# validate an otherwise ungrounded question.
GENERIC_DOMAIN_TERMS = frozenset({
    "company", "employee", "employees", "handbook", "policy", "policies",
    "rule", "rules", "hr", "portal", "work", "working", "day", "days",
    "month", "months", "year", "years", "time", "pay", "paid", "give",
    "given", "take", "taken", "allow", "allowed", "office", "india",
    "tarangini", "softworks", "person", "people", "staff", "manager",
    "actual", "actually", "really", "exact", "exactly", "current", "currently",
    "total", "held", "happen", "happens", "available", "provided", "mean", "means",
    "annual", "per", "cost", "amount", "limit", "number", "count", "long",
})

# Curated bidirectional / query-expansion synonyms for phrasing mismatches.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "memory": ("ram", "gb"),
    "ram": ("memory", "gb"),
    "engineer": ("software", "developer", "data"),
    "engineers": ("software", "developer", "data"),
    "developer": ("software", "engineer"),
    "reimburse": ("claim", "paid", "allowance"),
    "reimbursement": ("claim", "paid", "allowance"),
    "drive": ("vehicle", "car"),
    "appraisal": ("performance", "review", "rating"),
    "annual": ("year", "yearly"),
    "reply": ("answer", "respond"),
    "respond": ("answer", "reply"),
    "penalty": ("cost", "deducted", "breach"),
    "increment": ("performance", "review"),
    "resign": ("resignation", "notice", "leaving"),
    "resignation": ("resign", "notice", "leaving"),
    "quit": ("resign", "resignation", "notice"),
    "remote": ("home", "wfh", "hybrid"),
    "wfh": ("home", "hybrid"),
    "cab": ("taxi", "vehicle", "shift"),
    "taxi": ("cab", "auto", "rickshaw"),
    "scooter": ("two-wheeler", "vehicle", "bike"),
    "bike": ("two-wheeler", "vehicle"),
    "motorcycle": ("two-wheeler", "vehicle"),
    "salary": ("pay", "ctc", "payroll"),
    "compensation": ("salary", "pay", "ctc"),
    "checkup": ("check-up", "health", "clinic"),
    "counselling": ("counseling", "eap", "assistance"),
    "counseling": ("counselling", "eap", "assistance"),
    "therapy": ("counselling", "eap", "assistance"),
    "wedding": ("marriage",),
    "marriage": ("wedding",),
    "funeral": ("bereavement", "death"),
    "death": ("bereavement",),
    "father": ("paternity",),
    "mother": ("maternity",),
    "pregnant": ("maternity", "pregnancy"),
    "pregnancy": ("maternity",),
    "carryover": ("carry", "forward"),
    "encash": ("paid", "out", "unused"),
    "encashment": ("paid", "out", "unused"),
    "terminate": ("ends", "dismissal", "notice"),
    "terminated": ("dismissal", "notice"),
    "fired": ("dismissal", "disciplinary"),
    "pf": ("provident", "fund"),
    "gratuity": ("continuous", "service", "pf"),
    "insurance": ("cover", "insured", "policy"),
    "insured": ("sum", "insurance", "cover"),
    "lodging": ("hotel", "stay"),
    "accommodation": ("hotel", "stay"),
    "laptop": ("computer", "equipment", "device"),
    "password": ("passwords", "software"),
    "credentials": ("password", "passwords"),
    "holiday": ("holidays", "public", "floating"),
    "vacation": ("leave", "earned"),
    "pto": ("leave", "earned", "casual"),
}

_CURRENCY_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)?")


_HOW_LONG_RE = re.compile(r"\bhow\s+long\b", re.IGNORECASE)


def normalize_text(text: str) -> str:
    """Lowercase and normalize Indian-formatted numbers and currency symbols."""
    cleaned = _CURRENCY_COMMA_RE.sub("", text.lower().replace("₹", " "))
    cleaned = _HOW_LONG_RE.sub("how", cleaned)
    return cleaned.replace("-", " ")


def stem_token(tok: str) -> str:
    """Lightweight suffix normalizer for English HR terms."""
    if len(tok) <= 3 or tok[0].isdigit():
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith(("shes", "ches", "xes", "zes", "sses")) and len(tok) > 5:
        return tok[:-2]
    if tok == "bonuses":
        return "bonus"
    for suffix, repl in (
        ("ations", "at"),
        ("ation", "at"),
        ("ments", "ment"),
        ("ities", "ity"),
        ("ing", ""),
        ("ed", ""),
    ):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
            return tok[: -len(suffix)] + repl
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")) and len(tok) > 3:
        return tok[:-1]
    return tok


def tokenize(text: str, *, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Tokenize text with optional stopword removal and light stemming."""
    norm = normalize_text(text)
    raw_tokens = _TOKEN_RE.findall(norm)
    out: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in STOPWORDS:
            continue
        out.append(stem_token(tok) if stem else tok)
    return out


@dataclass
class RetrievalHit:
    """One retrieved section with scoring breakdown."""

    section: Section
    score: float
    bm25_score: float
    tfidf_score: float
    title_bonus: float
    matched_terms: set[str]


class HandbookRetriever:
    """Indexes active handbook sections for BM25, TF-IDF cosine, and hybrid search."""

    def __init__(self, data: HandbookIndexData, *, include_superseded: bool = False) -> None:
        self.data = data
        self.sections: list[Section] = (
            list(data.sections) if include_superseded else list(data.active_sections)
        )
        self.abbrs = data.abbreviations
        self._doc_tokens: list[list[str]] = []
        self._sec_title_tokens: list[set[str]] = []
        self._chap_title_tokens: list[set[str]] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_len: list[int] = []
        self._df: Counter[str] = Counter()
        self._idf: dict[str, float] = {}
        self._tfidf_vecs: list[dict[str, float]] = []
        self._avgdl: float = 1.0
        self._vocab: set[str] = set()
        self._sec_idx: dict[str, int] = {
            sec.section_id: idx for idx, sec in enumerate(self.sections)
        }
        self._build()

    def _build(self) -> None:
        n_docs = len(self.sections)
        for sec in self.sections:
            # Weight section heading higher than body; avoid leaking chapter title into unrelated sections
            combined = f"{sec.title} {sec.title} {sec.body}"
            if sec.chapter_intro and "|" in sec.chapter_intro:
                combined += f" {sec.chapter_intro}"
            tokens = tokenize(combined)
            tf = Counter(tokens)
            self._doc_tokens.append(tokens)
            self._sec_title_tokens.append(set(tokenize(sec.title)))
            self._chap_title_tokens.append(set(tokenize(sec.chapter_title)))
            self._doc_tf.append(tf)
            self._doc_len.append(len(tokens))
            for term in tf:
                self._df[term] += 1
                self._vocab.add(term)

        self._avgdl = (sum(self._doc_len) / n_docs) if n_docs else 1.0
        for term, df in self._df.items():
            # Okapi BM25 smoothed IDF
            self._idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

        for tf in self._doc_tf:
            vec: dict[str, float] = {}
            norm_sq = 0.0
            for term, count in tf.items():
                w = (1.0 + math.log(count)) * math.log((n_docs + 1.0) / (self._df[term] + 1.0))
                vec[term] = w
                norm_sq += w * w
            norm = math.sqrt(norm_sq) or 1.0
            for term in vec:
                vec[term] /= norm
            self._tfidf_vecs.append(vec)

    def expand_query_tokens(self, query: str) -> tuple[list[str], list[str]]:
        """Return (base_tokens, expanded_tokens) using handbook abbreviations and synonyms."""
        raw_norm = normalize_text(query)
        raw_words = _TOKEN_RE.findall(raw_norm)
        base = tokenize(query)
        expanded = list(base)
        seen = set(base)

        for w in raw_words:
            if w in self.abbrs:
                for t in tokenize(self.abbrs[w]):
                    if t not in seen:
                        expanded.append(t)
                        seen.add(t)
            if w in SYNONYMS:
                for syn in SYNONYMS[w]:
                    for t in tokenize(syn):
                        if t not in seen:
                            expanded.append(t)
                            seen.add(t)

        # Also check multi-word abbreviations / phrases
        if "f&f" in raw_norm and "f&f" in self.abbrs:
            for t in tokenize(self.abbrs["f&f"]):
                if t not in seen:
                    expanded.append(t)
                    seen.add(t)
        if "work from home" in raw_norm:
            for t in tokenize("hybrid wfh"):
                if t not in seen:
                    expanded.append(t)
                    seen.add(t)

        return base, expanded

    def _bm25_scores(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        scores: list[float] = []
        for idx, tf in enumerate(self._doc_tf):
            dl = self._doc_len[idx]
            score = 0.0
            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + k1 * (1.0 - b + b * dl / self._avgdl)
                score += idf * (freq * (k1 + 1.0)) / denom
            scores.append(score)
        return scores

    def _tfidf_scores(self, query_tokens: list[str]) -> list[float]:
        q_tf = Counter(query_tokens)
        n_docs = len(self.sections)
        q_vec: dict[str, float] = {}
        norm_sq = 0.0
        for term, count in q_tf.items():
            if term not in self._df:
                continue
            w = (1.0 + math.log(count)) * math.log((n_docs + 1.0) / (self._df[term] + 1.0))
            q_vec[term] = w
            norm_sq += w * w
        norm = math.sqrt(norm_sq) or 1.0
        for term in q_vec:
            q_vec[term] /= norm

        scores: list[float] = []
        for doc_vec in self._tfidf_vecs:
            dot = sum(w * doc_vec.get(term, 0.0) for term, w in q_vec.items())
            scores.append(dot)
        return scores

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[RetrievalHit]:
        """Rank sections using 'bm25', 'tfidf', or 'hybrid'."""
        base_tokens, expanded_tokens = self.expand_query_tokens(query)
        if not expanded_tokens:
            return []

        # Weight original tokens higher than synonym expansions
        weighted_tokens = base_tokens + base_tokens + expanded_tokens
        bm25_raw = self._bm25_scores(weighted_tokens)
        tfidf_raw = self._tfidf_scores(weighted_tokens)

        max_bm25 = max(bm25_raw) or 1.0
        max_tfidf = max(tfidf_raw) or 1.0
        exp_set = set(expanded_tokens)
        base_set = set(base_tokens)

        hits: list[RetrievalHit] = []
        for idx, sec in enumerate(self.sections):
            b_norm = bm25_raw[idx] / max_bm25 if max_bm25 > 0 else 0.0
            t_norm = tfidf_raw[idx] / max_tfidf if max_tfidf > 0 else 0.0

            sec_title_overlap = self._sec_title_tokens[idx] & exp_set
            chap_title_overlap = self._chap_title_tokens[idx] & exp_set
            q_cov = len(sec_title_overlap) / max(1, len(base_set))
            t_cov = len(sec_title_overlap) / max(1, len(self._sec_title_tokens[idx]))
            title_bonus = 0.25 * q_cov + 0.25 * t_cov + 0.05 * (len(chap_title_overlap) / max(1, len(base_set)))
            if sec.section_id.lower() in normalize_text(query):
                title_bonus += 0.5
            # General phrase-density bonus for multi-word policy concepts (e.g. "work from home")
            q_norm = normalize_text(query)
            sec_norm = normalize_text(f"{sec.title} {sec.body}")
            for phrase in ("work from home", "notice period", "casual leave", "earned leave", "sick leave", "floating holiday", "hotel limit"):
                if phrase in q_norm and phrase in sec_norm:
                    title_bonus += 0.12 * min(3, sec_norm.count(phrase))

            if mode == "bm25":
                score = bm25_raw[idx]
            elif mode == "tfidf":
                score = tfidf_raw[idx]
            else:
                score = 0.60 * b_norm + 0.40 * t_norm + title_bonus

            matched = set(self._doc_tf[idx].keys()) & exp_set
            hits.append(
                RetrievalHit(
                    section=sec,
                    score=score,
                    bm25_score=bm25_raw[idx],
                    tfidf_score=tfidf_raw[idx],
                    title_bonus=title_bonus,
                    matched_terms=matched,
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def has_topic_grounding(self, query: str, hit: RetrievalHit) -> bool:
        """Check whether specific content terms in the query actually appear in the matched section."""
        base_tokens, _ = self.expand_query_tokens(query)
        specific = [t for t in base_tokens if t not in GENERIC_DOMAIN_TERMS]
        if not specific:
            # All words were generic (e.g., "What are the office hours?")
            specific = base_tokens
        if not specific:
            return False

        sec_terms = set(self._doc_tf[self._sec_idx[hit.section.section_id]].keys())
        # Check each specific query token or any of its direct synonyms
        unstemmed_words = [
            w for w in _TOKEN_RE.findall(normalize_text(query)) if w not in STOPWORDS
        ]
        matched_specific = 0
        for tok in specific:
            candidates = {tok}
            for raw_w in unstemmed_words:
                if stem_token(raw_w) == tok:
                    for syn in SYNONYMS.get(raw_w, ()):
                        candidates.update(tokenize(syn))
                    if raw_w in self.abbrs:
                        candidates.update(tokenize(self.abbrs[raw_w]))
            if candidates & sec_terms:
                matched_specific += 1

        coverage = matched_specific / len(specific)
        if len(specific) >= 2 and coverage < 0.50:
            return False
        if len(specific) == 1 and coverage < 1.0:
            return False
        return hit.bm25_score >= 1.5
