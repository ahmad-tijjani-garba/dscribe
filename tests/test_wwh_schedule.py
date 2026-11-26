"""Exact solver for the Sterner et al. (2026) scheduling rules: optimality vs brute force, constraints, pipeline use."""

import itertools
import random

import pytest

from dscribe_ad.wwh_schedule import Element, _earliest, norm_text, schedule, words


def brute_force(elements, gaps, wpm=200.0, delta=10.0, no_repeat=False):
    """Try every subset/variant assignment; place each chosen element at its earliest feasible start."""
    best = 0.0
    choices = [[None] + list(range(len(e.variants))) for e in elements]
    for combo in itertools.product(*choices):
        end, score, ok, last = float("-inf"), 0.0, True, None
        for el, k in zip(elements, combo):
            if k is None:
                continue
            if no_repeat and last == norm_text(el.variants[k]):
                ok = False
                break
            last = norm_text(el.variants[k])
            dur = words(el.variants[k]) / (wpm / 60)
            d = _earliest(max(end, el.mid - delta - dur / 2), el.mid + delta - dur / 2, dur, gaps)
            if d is None:
                ok = False
                break
            end, score = d + dur, score + el.salience * dur
        if ok:
            best = max(best, score)
    return best


@pytest.mark.parametrize("seed", range(25))
def test_matches_brute_force(seed):
    rng = random.Random(seed)
    gaps, t = [], 0.0
    for _ in range(rng.randint(1, 4)):
        t += rng.uniform(0.5, 6)
        g = rng.uniform(1, 8)
        gaps.append((t, t + g))
        t += g
    vocab = "a man walks to the car and opens the door slowly while rain falls".split()
    els, pos = [], 0.0
    for i in range(rng.randint(1, 5)):
        pos += rng.uniform(0, 8)
        long = " ".join(rng.choice(vocab) for _ in range(rng.randint(3, 14)))
        short = " ".join(long.split()[: max(2, len(long.split()) // 2)])
        els.append(Element(f"s{i}", [long, short], (pos, pos + rng.uniform(1, 4)), rng.uniform(0.2, 1.0)))
    placed, score = schedule(els, gaps)
    assert score == pytest.approx(brute_force(els, gaps), abs=1e-6)
    # constraints: inside one gap, near its event, in order, no overlap
    prev_end = float("-inf")
    for p in placed:
        el = next(e for e in els if e.key == p.key)
        assert any(a - 1e-9 <= p.start and p.end <= b + 1e-9 for a, b in gaps)
        assert abs((p.start + p.end) / 2 - el.mid) <= 10 + 1e-9
        assert p.start >= prev_end - 1e-9
        prev_end = p.end


@pytest.mark.parametrize("seed", range(40))
def test_no_repeat_matches_brute_force(seed):
    """Few distinct wordings, so neighbouring elements often share a line."""
    rng = random.Random(1000 + seed)
    gaps, t = [], 0.0
    for _ in range(rng.randint(1, 4)):
        t += rng.uniform(0.5, 4)
        g = rng.uniform(2, 9)
        gaps.append((t, t + g))
        t += g
    lines = ["A man runs.", "a man runs", "The car stops.", "Rain falls on the empty street tonight."]
    els, pos = [], 0.0
    for i in range(rng.randint(2, 6)):
        pos += rng.uniform(0, 4)
        els.append(Element(f"s{i}", rng.sample(lines, rng.randint(1, 2)), (pos, pos + 2), rng.uniform(0.2, 1.0)))
    placed, score = schedule(els, gaps, no_repeat=True)
    assert score == pytest.approx(brute_force(els, gaps, no_repeat=True), abs=1e-6)
    assert all(norm_text(a.text) != norm_text(b.text) for a, b in zip(placed, placed[1:]))
    # without the rule the original optimum is unchanged
    assert schedule(els, gaps)[1] == pytest.approx(brute_force(els, gaps), abs=1e-6)


def reference_no_repeat(elements, gaps, wpm=200.0, delta=10.0):
    """Slow exact reference: Pareto pruning only among states with the same last wording, no cap."""
    gaps = sorted(gaps)
    front = [(float("-inf"), 0.0, None)]
    for el in elements:
        new = list(front)
        for end, score, last in front:
            for text in el.variants:
                key = norm_text(text)
                if last is not None and key == last:
                    continue
                dur = words(text) / (wpm / 60)
                d = _earliest(max(end, el.mid - delta - dur / 2), el.mid + delta - dur / 2, dur, gaps)
                if d is not None:
                    new.append((d + dur, score + el.salience * dur, key))
        groups = {}
        for st in new:
            groups.setdefault(st[2], []).append(st)
        front = []
        for g in groups.values():
            g.sort(key=lambda s: (s[0], -s[1]))
            best = float("-inf")
            for st in g:
                if st[1] > best + 1e-12:
                    front.append(st)
                    best = st[1]
    return max(s[1] for s in front)


@pytest.mark.parametrize("seed", range(12))
def test_no_repeat_matches_reference_on_large_instances(seed):
    """Instances too large for brute force, with few wordings, where a cap on the states could bind."""
    rng = random.Random(5000 + seed)
    gaps, t = [], 0.0
    for _ in range(40):
        t += rng.uniform(0.3, 3)
        g = rng.uniform(1, 7)
        gaps.append((t, t + g))
        t += g
    lines = ["A man runs.", "The car stops.", "She looks up.", "Rain falls on the empty street tonight.",
             "He turns away from the window."]
    els, pos = [], 0.0
    for i in range(80):
        pos += rng.uniform(0, 2.5)
        els.append(Element(f"s{i}", rng.sample(lines, rng.randint(1, 3)), (pos, pos + 2), rng.uniform(0.2, 1.0)))
    placed, score = schedule(els, gaps, no_repeat=True)
    assert score == pytest.approx(reference_no_repeat(els, gaps), abs=1e-6)
    assert all(norm_text(a.text) != norm_text(b.text) for a, b in zip(placed, placed[1:]))


def test_prune_needs_two_different_wordings_to_drop_a_state():
    from dscribe_ad.wwh_schedule import prune

    a = (1.0, 5.0, ("p",), "w1")
    b = (1.0, 5.0, ("p",), "w2")
    same = (1.5, 4.5, ("p",), "w3")
    x = (2.0, 4.0, ("p",), "w3")
    # one better state with another wording is not enough: the next line might repeat that wording
    assert x in prune([a, x], no_repeat=True)
    # two better states with different wordings are enough: one of them can take any next line
    assert x not in prune([a, b, x], no_repeat=True)
    # a better state with the same wording is enough
    assert x not in prune([same, x], no_repeat=True)
    # without no_repeat, any better state is enough
    plain = [(s[0], s[1], s[2], "") for s in (a, x)]
    assert plain[1] not in prune(plain, no_repeat=False)


def test_no_repeat_drops_the_second_copy_or_takes_another_variant():

    gaps = [(0.0, 30.0)]
    same = Element("s1", ["The raptor's head turns toward the ship."], (0, 2), 0.6)
    copy = Element("s2", ["The raptor's head turns toward the ship."], (2, 4), 0.6)
    alt = Element("s3", ["The raptor's head turns toward the ship.", "The ship rises."], (4, 6), 0.6)
    placed, _ = schedule([same, copy], gaps)
    assert len(placed) == 2                                   # the WWH rules alone keep both copies
    placed, _ = schedule([same, copy], gaps, no_repeat=True)
    assert [p.key for p in placed] == ["s1"]
    placed, _ = schedule([same, alt], gaps, no_repeat=True)
    assert [p.text for p in placed] == ["The raptor's head turns toward the ship.", "The ship rises."]


def test_prefers_longest_fitting_variant_and_moves_into_a_later_gap():
    els = [Element("s1", ["one two three four five six seven eight nine ten", "one two three"], (0, 2), 1.0)]
    placed, _ = schedule(els, [(0.0, 1.5), (4.0, 8.0)])        # 10 words = 3 s at 200 wpm: only the 2nd gap fits
    assert placed[0].variant == 0 and placed[0].start == pytest.approx(4.0)


def test_measured_durations_replace_the_word_rate():
    # 3 words = 0.9 s at 200 wpm, which fits the 1 s pause; measured at 1.6 s it does not, and the shorter
    # variant (measured 0.8 s) is chosen instead
    els = [Element("s1", ["one two three", "one"], (0.0, 1.0), 1.0)]
    placed, _ = schedule(els, [(0.0, 1.0)])
    assert placed[0].variant == 0
    els[0].durations = [1.6, 0.8]
    placed, score = schedule(els, [(0.0, 1.0)])
    assert placed[0].variant == 1 and placed[0].end - placed[0].start == pytest.approx(0.8)
    assert score == pytest.approx(0.8)


def test_centring_moves_lines_towards_the_event_without_changing_the_objective():
    rng = random.Random(11)
    for _ in range(200):
        els, t = [], 0.0
        for i in range(rng.randint(1, 6)):
            t += rng.uniform(0.5, 6.0)
            v = [" ".join(["w"] * rng.randint(1, 8)) for _ in range(rng.randint(1, 2))]
            els.append(Element(f"e{i}", v, (t, t + rng.uniform(0.5, 3.0)), 1.0))
        gaps, g = [], 0.0
        while g < t + 12:
            a = g + rng.uniform(0.2, 2.0)
            gaps.append((a, a + rng.uniform(1.0, 8.0)))
            g = gaps[-1][1]
        base, s0 = schedule(els, gaps, delta=4.0)
        moved, s1 = schedule(els, gaps, delta=4.0, centre_on_event=True)
        assert s1 == pytest.approx(s0)
        assert [(p.key, p.text) for p in moved] == [(p.key, p.text) for p in base]
        for b, m in zip(base, moved):
            el = els[m.element]
            assert m.start >= b.start - 1e-9                                       # only later
            assert abs((m.start + m.end) / 2 - el.mid) <= abs((b.start + b.end) / 2 - el.mid) + 1e-9
            assert abs((m.start + m.end) / 2 - el.mid) <= 4.0 + 1e-9               # still within delta
            assert any(a - 1e-9 <= m.start and m.end <= c + 1e-9 for a, c in gaps)  # inside one pause
        assert all(moved[i].end <= moved[i + 1].start + 1e-9 for i in range(len(moved) - 1))


