"""Prepare paired supervised data without leaking across split boundaries."""
from collections import Counter
import re
from .agent import numbers

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def prepare_pairs(frame):
    pairs = []
    dropped = 0
    for pair_id, group in frame.groupby("pair_id"):
        source = group.loc[group.label == 1, "teks"].iloc[0]
        target = group.loc[group.label == 0, "teks"].iloc[0]
        # Avoid teaching changes to numeric values or deletion of capital acronyms.
        acronyms = lambda s: set(re.findall(r"\b[A-Z]{2,}[A-Z0-9]*\b", s))
        if numbers(source) != numbers(target) or not acronyms(source).issubset(acronyms(target)):
            dropped += 1
            continue
        pairs.append({"pair_id": int(pair_id), "domain": str(group.domain.iloc[0]),
                      "source": str(source), "target": str(target)})
    return pairs, dropped


def reference_overlap(prediction, reference):
    """Unigram overlap for inspection; NOT a semantic accuracy or readability score."""
    tokens = lambda s: re.findall(r"\b\w+\b", s.casefold())
    p, r = Counter(tokens(prediction)), Counter(tokens(reference))
    overlap = sum((p & r).values())
    return 2 * overlap / max(1, sum(p.values()) + sum(r.values()))
