from reviewer.eval.match import match, metrics


def p(t, sub, cat="Visual defect", d="x"):
    return {"timecode": t, "subtype": sub, "category": cat, "description": d}


def g(t, sub, cat="Visual defect", d="x"):
    return {"t": t, "subtype": sub, "category": cat, "description": d}


def never(a, b):
    return False


def test_one_to_one_nearest():
    preds = [p(10.0, "glitch"), p(10.5, "glitch")]
    gts = [g(10.4, "glitch")]
    pairs = match(preds, gts, judge=never)
    assert pairs == [(1, 0, pairs[0][2])] and abs(pairs[0][2] - 0.1) < 1e-9


def test_window_and_judge():
    assert match([p(10, "glitch")], [g(12.5, "glitch")], judge=never) == []  # outside 2 s
    assert match([p(10, "hands")], [g(10, "glitch")], judge=never) == []  # different problem
    assert len(match([p(10, "hands")], [g(10, "glitch")], judge=lambda a, b: True)) == 1
    assert len(match([p(10, "hook", "Story")], [g(14, "hook", "Story")], judge=never)) == 1  # story ±5 s


def test_metrics():
    m = metrics([p(1, "a"), p(2, "b")], [g(1, "a"), g(5, "c"), g(9, "d")], [(0, 0, 0.0)])
    assert m["recall"] == 1 / 3 and m["precision"] == 0.5 and m["median_dt"] == 0.0
