"""Rank the small failure corpus locally with two BM25 fields."""

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path


_CASE_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE | re.ASCII)
_HYPHENATED_COMPOUND = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")
_BATCH_DURATION = re.compile(r"\b\d+(?:\.\d+)?(?=\s*(?:ms|s)\s+per\s+batch\b)")
_NUMERIC_JOB_REFERENCE = re.compile(
    r"\bjob(?:[ \t_.-]*id)?(?:[ \t]*[:=][ \t]*(?:#[ \t]*)?|[ \t]*#[ \t]*|[ \t]+)"
    r"(?:`[0-9]+`|[0-9]+)(?!\w|[./:-]\w)",
    re.IGNORECASE,
)
_STOP_WORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have "
    "how i in into is it me my of on or our should that the their there these they "
    "this to was we were what when where which who will with would you your "
    "error errors job jobs".split()
)
_CONTEXT_TERMS = frozenset(
    "cluster gpu gpus job jobs model models node nodes run running service "
    "team teams training worker workers workload workloads".split()
)


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _tokens(text: str) -> list[str]:
    split_case = _CASE_BOUNDARY.sub(" ", text)
    words = _TOKEN.findall(split_case.casefold())
    words.extend(word.casefold() for word in _TOKEN.findall(text) if _CASE_BOUNDARY.search(word))
    return [word for word in words if word not in _STOP_WORDS]


def _diagnostic_text(log: str) -> str:
    lines = []
    seen_warnings = set()
    for line in log.splitlines():
        message = line.lstrip()
        if message.startswith(("INFO ", "DEBUG ")):
            continue
        if message.startswith(("WARN ", "WARNING ")):
            # Timing samples can repeat with different durations. Keep numeric error codes.
            template = _BATCH_DURATION.sub("#", message.casefold().rstrip())
            if template in seen_warnings:
                continue
            seen_warnings.add(template)
        lines.append(line)
    return "\n".join(lines)


def _load_english_stemmer() -> Callable[[str], str]:
    try:
        from snowballstemmer import stemmer
    except ModuleNotFoundError as error:
        if error.name != "snowballstemmer":
            raise
        raise ValueError("--stemming requires installation from requirements-retrieval.txt") from error

    @lru_cache(maxsize=4096)
    def stem_word(word: str) -> str:
        if len(word) < 4 or not word.isascii() or not word.isalpha():
            return word
        # Cache the result. The mutable stemmer instance belongs to this call.
        return stemmer("english").stemWord(word)

    return stem_word


@dataclass(frozen=True)
class FailureRecord:
    id: str
    team: str
    log: str
    resolution: str


class _BM25:
    def __init__(self, documents: list[list[str]]):
        self.term_counts = [Counter(terms) for terms in documents]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.average_length = (sum(self.lengths) / len(documents) if documents else 0) or 1
        document_frequency = Counter(term for counts in self.term_counts for term in counts)
        self.idf = {
            term: math.log1p((len(documents) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def score(self, row: int, terms: list[str]) -> float:
        k1, b = 1.2, 0.75
        counts = self.term_counts[row]
        length_penalty = k1 * (1 - b + b * self.lengths[row] / self.average_length)
        return sum(
            self.idf[term] * counts[term] * (k1 + 1) / (counts[term] + length_penalty)
            for term in terms
            if term in counts
        )


class FailureIndex:
    """Index diagnostics and recorded resolutions, keeping original fields for display."""

    def __init__(self, records: list[FailureRecord], *, stemming: bool = False):
        self._records = tuple(records)
        self._stem_word = _load_english_stemmer() if stemming else None
        self._evidence_context = _CONTEXT_TERMS.union(self._stem_aliases(_CONTEXT_TERMS))
        log_tokens = [_tokens(_diagnostic_text(record.log)) for record in records]
        resolution_tokens = [_tokens(record.resolution) for record in records]
        self._literal_vocabulary = {
            term for document in log_tokens + resolution_tokens for term in document
        }
        self._logs = _BM25([words + self._stem_aliases(words) for words in log_tokens])
        self._resolutions = _BM25([words + self._stem_aliases(words) for words in resolution_tokens])
        self._vocabulary = self._logs.idf.keys() | self._resolutions.idf.keys()

    def _stem_aliases(self, terms: Iterable[str]) -> list[str]:
        stem_word = self._stem_word
        if stem_word is None:
            return []
        return [alias for term in terms if (alias := stem_word(term)) != term]

    def _has_failure_evidence(self, query_terms: set[str]) -> bool:
        informative = query_terms - self._evidence_context
        stem_word = self._stem_word
        if stem_word is None:
            resolution_terms = informative
            # Admit regular plurals as diagnostic evidence in the dependency-free mode.
            variants = {
                term[:-1]
                for term in informative
                if len(term) >= 5 and term.isalpha() and term.endswith("s") and not term.endswith("ss")
            }
        else:
            # Count each normalized word once when asking for corroboration in one fix.
            resolution_terms = {stem_word(term) for term in informative} - self._evidence_context
            variants = resolution_terms

        if any(term in self._logs.idf for term in informative | variants):
            return True
        return len(resolution_terms) >= 2 and any(
            len(resolution_terms.intersection(fix)) >= 2
            for fix in self._resolutions.term_counts
        )

    @classmethod
    def from_jsonl(cls, path: str | Path, *, stemming: bool = False) -> "FailureIndex":
        return cls([FailureRecord(**row) for row in read_jsonl(path)], stemming=stemming)

    def search(self, query: str, limit: int = 5) -> list[dict]:
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        return [{**asdict(record), "score": score} for score, record in self._rank(query)[:limit]]

    def ranked_ids(self, query: str) -> list[str]:
        """Return every ID admitted by search, in score order."""
        return [record.id for _, record in self._rank(query)]

    def _rank(self, query: str) -> list[tuple[float, FailureRecord]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty text")

        text = _NUMERIC_JOB_REFERENCE.sub(" ", _diagnostic_text(query))
        query_terms = set(_tokens(text))
        for compound in _HYPHENATED_COMPOUND.findall(text.casefold()):
            joined = compound.replace("-", "")
            if joined in self._literal_vocabulary:
                query_terms.add(joined)

        if not self._has_failure_evidence(query_terms):
            return []

        stems_only = self._stem_word is not None and query_terms.isdisjoint(self._literal_vocabulary)
        query_terms.update(self._stem_aliases(query_terms))
        if stems_only:
            query_terms.intersection_update(self._vocabulary)
            if len(query_terms) < 2:
                return []

        terms = sorted(query_terms)
        ranked = []
        for index, record in enumerate(self._records):
            if stems_only:
                log_terms = self._logs.term_counts[index]
                resolution_terms = self._resolutions.term_counts[index]
                if sum(term in log_terms or term in resolution_terms for term in terms) < 2:
                    continue
            score = self._logs.score(index, terms) + 0.5 * self._resolutions.score(index, terms)
            if score > 0:
                ranked.append((score, record))

        ranked.sort(key=lambda match: (-match[0], match[1].id))
        return ranked
