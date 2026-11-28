"""Scheduler with the rules of Sterner et al. (2026), "What, When, and How: Audio Description as Constrained
Global Optimization" (arXiv 2609.30121), solved exactly by dynamic programming. Used as an ablation against our
selector, on the same candidate lines.

Their MILP (Section 3): choose for each element i whether to describe it (x_i), which variant k (y_ik) and the
delivery start d_i so that
    maximise   sum_i sum_k  salience_i * l_ik * y_ik             (l_ik = narration seconds at `wpm` words/min)
    s.t.       [d_i, d_i + L_i] inside one dialogue gap
               |d_i + L_i/2 - m_i| <= delta                       (m_i = midpoint of the element's occurrence span)
               d_i + L_i <= d_u   for chosen i < u                (textual order, no overlap)
Because the order is fixed, the optimum can be found exactly: process elements in order, keep the Pareto front of
(end time of the last narration, objective); for each kept state either skip the element or deliver one variant
at the earliest feasible start (an earlier end never hurts later elements). Their paper uses Gurobi with a
10-minute limit per scene; this solver has no time limit and no optimality gap.

With no_repeat (two consecutive narrations may not share a wording) a state also carries the last wording, and a
state X (end e, score v, last wording w) is discarded only when it cannot be needed:
    - another state with the same last wording ends no later and scores at least as high, or
    - two states with different last wordings both end no later and score at least as high (whatever wording comes
      next after X, at least one of them may also take it), or
    - the empty schedule (no wording yet) does.
These rules never discard the optimum, so no cap on the number of states is needed.

Speed (2026-11-28; the Thai drama pilot's longer lines made this stage take 300-650 s on 4 CPUs): a state whose end
lies before the earliest start any later element could ever have does not constrain the future, so all such states
are given that same end and the pruning keeps only the best of them; paths are linked (no copying); the gap for a
start is found by bisection. None of this changes the result: the schedule is still the exact optimum.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass

Interval = tuple[float, float]


def words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text))


@dataclass
class Element:
    key: str                 # e.g. slot id
    variants: list[str]      # wordings, any order
    span: Interval           # where the described content occurs
    salience: float = 1.0
    durations: list[float] | None = None   # spoken seconds per variant (e.g. measured TTS); None: words at `wpm`

    @property
    def mid(self) -> float:
        return (self.span[0] + self.span[1]) / 2


@dataclass
class Placed:
    key: str
    text: str
    start: float
    end: float
    variant: int
    element: int = -1        # index of the element in the input list


def _earliest(lo: float, hi: float, dur: float, gaps: list[Interval], ends: list[float] | None = None) -> float | None:
    """Earliest d in [lo, hi] with [d, d+dur] inside one gap (gaps sorted, disjoint; `ends`: their ends, for
    bisection)."""
    first = bisect_left(ends, lo) if ends is not None else 0
    for a, b in gaps[first:]:
        if b < lo:
            continue
        d = max(lo, a)
        if d > hi:
            return None
        if d + dur <= b + 1e-9:
            return d
    return None


def norm_text(text: str) -> str:
    """Wording without case or punctuation: 'A man runs.' == 'a man runs'."""
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def prune(states: list[tuple], no_repeat: bool) -> list[tuple]:
    """Keep the states (end, score, path, last wording) that can still lead to an optimum (see the module docstring).
    Without no_repeat this is the plain Pareto front of (earliest end, highest score)."""
    states = sorted(states, key=lambda s: (s[0], -s[1]))
    kept, eps = [], 1e-12
    if not no_repeat:
        best = float("-inf")
        for st in states:
            if st[1] > best + eps:
                kept.append(st)
                best = st[1]
        return kept
    universal = float("-inf")                       # best score of the empty schedule seen so far
    by_word: dict[str, float] = {}                  # best score per last wording seen so far
    top: list[tuple[float, str]] = []               # the two best scores with different last wordings
    for st in states:                               # every earlier state ends no later than st
        _, score, path, last = st
        dominated = (universal >= score - eps
                     or (bool(path) and by_word.get(last, float("-inf")) >= score - eps)
                     or (len(top) == 2 and top[1][0] >= score - eps))
        if not dominated:
            kept.append(st)
        if not path:
            universal = max(universal, score)
            continue
        by_word[last] = max(by_word.get(last, float("-inf")), score)
        entries = [e for e in top if e[1] != last] + [(by_word[last], last)]
        top = sorted(entries, reverse=True)[:2]
    return kept


def centre(placed: list[Placed], elements: list[Element], gaps: list[Interval]) -> list[Placed]:
    """Move each placed line later, towards the midpoint of its event, as far as its pause and the next line allow.

    The dynamic program places every line at its earliest feasible start, which is what keeps it exact, but among
    schedules with the same objective it then prefers the earliest; this pass breaks that tie towards the event.
    Working from the last line back, a line is shifted to start at (event midpoint - duration / 2) if that is later,
    but never past the end of its own pause or the start of the next line. The objective, the chosen wordings, the
    order and every WWH constraint are unchanged (a line only moves towards its event)."""
    gaps = sorted(gaps)
    out = list(placed)
    limit = float("inf")
    for i in range(len(out) - 1, -1, -1):
        p = out[i]
        dur = p.end - p.start
        gap_end = next((b for a, b in gaps if a <= p.start + 1e-9 and p.end <= b + 1e-9), p.end)
        el = elements[p.element] if 0 <= p.element < len(elements) else None
        target = (el.mid - dur / 2) if el is not None else p.start
        start = min(max(p.start, target), min(gap_end, limit) - dur)
        start = max(start, p.start)
        out[i] = Placed(p.key, p.text, start, start + dur, p.variant, p.element)
        limit = start
    return out


def schedule(elements: list[Element], gaps: list[Interval], wpm: float = 200.0, delta: float = 10.0,
             max_front: int | None = None, no_repeat: bool = False,
             centre_on_event: bool = False) -> tuple[list[Placed], float]:
    """Exact optimum. Elements must be in delivery order. max_front optionally caps the number of states (the result
    is then no longer guaranteed optimal); by default there is no cap.

    no_repeat: two consecutive narrations may not have the same wording (an addition to the WWH rules; neighbouring
    slots often get the same line). Still exact, with the pruning rules of the module docstring.
    Element.durations, when given, replace the words-per-minute estimate (e.g. durations of the rendered voice).
    centre_on_event: afterwards move each line towards its event within its pause (see centre); same objective.
    """
    gaps = sorted((a, b) for a, b in gaps if b > a)
    ends = [b for _, b in gaps]

    def variants(el: Element) -> list[tuple[int, str, str, float]]:
        out = []
        for k, text in enumerate(el.variants):
            n = words(text)
            if not n:
                continue
            dur = el.durations[k] if el.durations is not None else n / (wpm / 60.0)
            if dur > 0:
                out.append((k, text, norm_text(text), dur))
        return out

    options = [variants(el) for el in elements]
    # floor[i]: no element from i on can start before this, so an earlier end does not matter from then on
    floor = [float("inf")] * (len(elements) + 1)
    for i in range(len(elements) - 1, -1, -1):
        own = min((elements[i].mid - delta - dur / 2 for *_, dur in options[i]), default=float("inf"))
        floor[i] = min(floor[i + 1], own)
    # state: (end time, score, path, last wording); path is a linked list (previous path, Placed) or ()
    front: list[tuple[float, float, tuple, str]] = [(float("-inf"), 0.0, (), "")]
    for idx, el in enumerate(elements):
        new = list(front)                                   # skipping the element keeps every state
        for end, score, path, last in front:
            for k, text, key, dur in options[idx]:
                if no_repeat and path and key == last:
                    continue
                lo = max(end, el.mid - delta - dur / 2)
                hi = el.mid + delta - dur / 2
                d = _earliest(lo, hi, dur, gaps, ends)
                if d is None:
                    continue
                new.append((d + dur, score + el.salience * dur, (path, Placed(el.key, text, d, d + dur, k, idx)),
                            key if no_repeat else ""))
        bound = floor[idx + 1]
        if bound > float("-inf"):                           # ends before every later start are all equivalent
            new = [(bound if st[0] < bound else st[0], *st[1:]) for st in new]
        front = prune(new, no_repeat)
        if max_front is not None and len(front) > max_front:
            front = front[:max_front]                       # optional cap: optimality no longer guaranteed
    end, score, path, _ = max(front, key=lambda s: s[1])
    placed = []
    while path:
        path, p = path
        placed.append(p)
    placed.reverse()
    if centre_on_event:
        placed = centre(placed, elements, gaps)
    return placed, score
