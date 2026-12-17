"""Rank a *pair* of passages, with an auditable title-mention graph.

Only the question and candidate texts enter this module. Training data adapters
and label-dependent evaluation live in benchmark.py.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np

WORD = re.compile(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+", re.UNICODE)
STOP = frozenset(
    "a an the and of for at by on in is as to or it from was with that were which "
    "who what how when where did do does has had be are this his her its 的 是 在 了".split()
)
# Coefficients are trained together, including the interaction terms in BRIDGE.
LOCAL = (
    "bm25_sum",
    "bm25_floor",
    "title_hits",
    "both_named",
    "title_recall",
    "phrase_share",
    "query_union",
    "weaker_gain",
    "lexical_overlap",
    "sentence_peak",
    "intro_gain",
)
BRIDGE = (
    "mention",
    "bidirectional",
    "thin_link",
    "source_anchor",
    "target_gain",
    "witness_overlap",
    "answer_side",
    "ungrounded_fanout",
)
FEATURES = LOCAL + BRIDGE


def tokens(text: str) -> tuple[str, ...]:
    return tuple(WORD.findall(text.casefold()))


def phrase(words: tuple[str, ...]) -> str:
    """Guard both edges so e.g. 'York' cannot match 'Yorkshire'."""
    return " " + " ".join(words) + " "


@dataclass(frozen=True)
class Passage:
    title: str
    sentences: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("Each title must be a nonempty string")
        if isinstance(self.sentences, str) or not all(isinstance(s, str) for s in self.sentences):
            raise ValueError("sentences must be a sequence of strings")
        object.__setattr__(self, "sentences", tuple(self.sentences))


@dataclass(frozen=True)
class Lattice:
    passages: tuple[Passage, ...]
    pairs: tuple[tuple[int, int], ...]
    rows: np.ndarray
    links: dict[tuple[int, int], int]

    def titles(self, row: int) -> tuple[str, str]:
        a, b = self.pairs[row]
        return self.passages[a].title, self.passages[b].title


def build(question: str, candidates: list[Passage]) -> Lattice:
    """Construct one row per unordered pair. Sort once for stable tie-breaking."""
    docs = tuple(sorted(candidates, key=lambda d: d.title))
    n = len(docs)
    if not question.strip() or not 2 <= n <= 64:
        raise ValueError("Supply a question and 2 to 64 candidate passages")
    if len({d.title for d in docs}) != n:
        raise ValueError("Titles must uniquely identify candidates")

    q = tokens(question)
    qtext = phrase(q)
    qset = set(q) - STOP or set(q)
    qgrams = set(pairwise(q))
    titles = [tokens(d.title) for d in docs]
    stems = [tokens(re.sub(r"\s*\([^()]*\)\s*$", "", d.title)) for d in docs]
    stems = [s if s else t for s, t in zip(stems, titles, strict=True)]
    sents = [[tokens(s) for s in d.sentences] for d in docs]
    texts = [
        title + tuple(w for s in ss for w in s) for title, ss in zip(titles, sents, strict=True)
    ]
    df = Counter(w for t in texts for w in set(t))
    idf = {w: math.log((n + 1) / (freq + 0.5)) for w, freq in df.items()}
    total = math.fsum(idf.get(w, 0) for w in qset) or 1.0

    def coverage(words):
        return math.fsum(idf.get(w, 0) for w in qset.intersection(words)) / total

    average = max(1.0, sum(map(len, texts)) / n)
    bm, named, title_recall, grams, matched, peak, intro = [], [], [], [], [], [], []
    for stem, t, ss in zip(stems, texts, sents, strict=True):
        tf = Counter(t)
        norm = 1.2 * (0.25 + 0.75 * len(t) / average)
        bm.append(math.fsum(idf[w] * tf[w] * 2.2 / (tf[w] + norm) for w in qset if tf[w]))
        named.append(int(bool(set(stem) - STOP) and phrase(stem) in qtext))
        keys = set(stem) - STOP
        title_recall.append(len(keys & qset) / max(1, len(keys)))
        grams.append(set(pairwise(t)) & qgrams)
        matched.append(qset.intersection(t))
        hits = [coverage(s) for s in ss]
        peak.append(max(hits, default=0))
        intro.append(hits[0] if hits else 0)

    # Each directed edge has a sentence witness. When a name occurs many
    # times, retain the occurrence most grounded in the question.
    links = {}
    for i, ss in enumerate(sents):
        surfaces = list(map(phrase, ss))
        for j, stem in enumerate(stems):
            if i == j or not set(stem) - STOP:
                continue
            needle = phrase(stem)
            indices = [k for k, surface in enumerate(surfaces) if needle in surface]
            if indices:
                links[i, j] = max(indices, key=lambda k: coverage(ss[k]))
    incoming = Counter(j for i, j in links)
    outgoing = Counter(i for i, j in links)
    all_words = [set(t) - STOP for t in texts]
    pairs = tuple(combinations(range(n), 2))
    rows = []
    for a, b in pairs:
        left = matched[a] - matched[b]
        right = matched[b] - matched[a]
        overlap = all_words[a] & all_words[b]
        shared = math.fsum(idf[w] for w in overlap - qset)
        local = [
            bm[a] + bm[b],
            min(bm[a], bm[b]),
            named[a] + named[b],
            named[a] * named[b],
            title_recall[a] + title_recall[b],
            len(grams[a] | grams[b]) / max(1, len(qgrams)),
            coverage(matched[a] | matched[b]),
            min(coverage(left), coverage(right)),
            shared / math.sqrt(max(1, len(all_words[a]) * len(all_words[b]))),
            peak[a] + peak[b],
            intro[a] + intro[b],
        ]
        directed = []
        for i, j in ((a, b), (b, a)):
            if (i, j) not in links:
                continue
            witness = sents[i][links[i, j]]
            # A promiscuous name costs more in both directions. A witness
            # need not repeat a target's name that the question already has.
            strength = 1.0 / math.sqrt(outgoing[i] * incoming[j])
            anchor = coverage(matched[i]) + named[i]
            gain = coverage(matched[j] - matched[i])
            directed.append(
                (
                    strength,
                    anchor,
                    gain,
                    coverage(set(witness) - set(stems[j])),
                    anchor * (1 - named[j]) * strength,
                    math.log1p(outgoing[i] - 1) * (1 - named[i]),
                )
            )
        bridge = [int(bool(directed)), int(len(directed) == 2)]
        bridge.extend(map(max, zip(*directed, strict=True)) if directed else [0.0] * 6)
        rows.append(local + bridge)
    return Lattice(docs, pairs, np.asarray(rows, dtype=float), links)


# Learned on the training split only. benchmark.py writes replacement JSON.
DEFAULT = [
    0.5008278,
    -0.3585806,
    1.3863171,
    3.7411949,
    0.1472589,
    8.1797551,
    2.5348347,
    5.2564493,
    5.8465638,
    -3.1739848,
    2.9680537,
    0.9749862,
    -2.9532029,
    1.6840093,
    -1.125309,
    2.3072903,
    2.1607018,
    4.781962,
    0.2125109,
]


def rank(question: str, candidates: list[Passage], weights=DEFAULT) -> dict:
    """Return a pair, its best alternative and the score-difference ledger."""
    grid = build(question, candidates)
    w = np.asarray(weights, dtype=float)
    if w.shape != (len(FEATURES),) or not np.isfinite(w).all():
        raise ValueError(f"Expected {len(FEATURES)} finite weights")
    scores = grid.rows @ w
    order = np.argsort(-scores, kind="stable")
    win = int(order[0])
    no_link = int(np.argmax(grid.rows[:, : len(LOCAL)] @ w[: len(LOCAL)]))
    a, b = grid.pairs[win]
    witnesses = []
    for i, j in ((a, b), (b, a)):
        k = grid.links.get((i, j))
        if k is not None:
            witnesses.append(
                {
                    "source": grid.passages[i].title,
                    "target": grid.passages[j].title,
                    "sentence_index": k,
                    "text": grid.passages[i].sentences[k],
                }
            )
    result = {
        "selected": grid.titles(win),
        "witnesses": witnesses,
        "without_link_terms": grid.titles(no_link),
        "runner_up": None,
        "margin": None,
        "contributions": {},
    }
    if len(order) > 1:
        alt = int(order[1])
        delta = (grid.rows[win] - grid.rows[alt]) * w
        result.update(
            runner_up=grid.titles(alt),
            margin=float(scores[win] - scores[alt]),
            contributions={FEATURES[i]: float(delta[i]) for i in np.argsort(-abs(delta))},
        )
    return result


def example():
    return "Which river crosses the hometown of the engineer who designed Lark Pier?", [
        Passage("Lark Pier", ("The old bridge was rebuilt to plans by engineer Mina Dove.",)),
        Passage("Mina Dove", ("The civil engineer grew up in Rill, a city on the river Sen.",)),
        Passage("Pier safety", ("Every river crossing needs an engineer to inspect the pier.",)),
        Passage("Lark River", ("A marshland river crosses a protected bird sanctuary.",)),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, nargs="?", help="JSON with question and passages")
    parser.add_argument("--model", type=Path, help="Custom weights from benchmark.py")
    args = parser.parse_args()
    q, docs = example()
    if args.case:
        data = json.loads(args.case.read_text(encoding="utf-8"))
        q = data["question"]
        docs = [Passage(x["title"], x["sentences"]) for x in data["passages"]]
    weights = DEFAULT
    if args.model:
        model = json.loads(args.model.read_text(encoding="utf-8"))
        if model["features"] != list(FEATURES):
            parser.error("Model features do not match this version")
        weights = model["weights"]
    print(json.dumps(rank(q, docs, weights), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
