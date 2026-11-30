"""audit: which edit an area needs, from closed-book and fact-in-the-prompt hits."""
from wisetrim_lab import audit


def row(area, subject, wording):
    return {"task_id": area, "group_id": subject, "wording": wording}


def test_an_area_weak_on_one_wording_is_not_known():
    # H117h: 0.925 on the audited wordings read as "known"; the model was at chance on a wording nobody had audited
    rows = [row("battery", s, w) for s in range(20) for w in range(5)]
    closed = [int(r["wording"] < 4 or r["group_id"] < 10) for r in rows]  # wording 4: half right
    t = audit.table(rows, closed, [1] * len(rows))["battery"]
    assert t["closed"] == 0.9 and t["worst wording"] == [4, 0.5] and t["reading"] == "known in some wordings"
    assert audit.table(rows, [1] * len(rows), [1] * len(rows))["battery"]["reading"] == "known"


def test_gap_and_missing_skill_are_told_apart_per_area():
    rows = [row(a, s, w) for a in ("desk", "customs") for s in range(10) for w in range(2)]
    closed = [int(r["group_id"] < 2) for r in rows]  # 0.2 closed book in both areas
    book = [1 if r["task_id"] == "desk" else int(r["group_id"] < 5) for r in rows]  # the note fixes desk, not customs
    t = audit.table(rows, closed, book)
    assert t["desk"]["reading"] == "knowledge gap" and t["customs"]["reading"] == "skill missing"
    assert t["desk"]["gap"][0] == 80.0 and t["desk"]["per subject"][0] == [2, 2, 2] and t["desk"]["per subject"][9] == [0, 2, 2]
