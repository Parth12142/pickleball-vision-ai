from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest

from pbbase.models.step4_eval import passes_gate, read_target, summarize
from scripts.package_step4 import read_review, sample

ROOT = Path(__file__).resolve().parents[2]


def test_pilot_counts_and_valid_notebook():
    reviewed = read_review(ROOT / "reports/step4_labels.csv")
    counts = Counter((r["split"], r["action"] == "background")
                     for frames in reviewed.values() for rows in frames.values() for r in rows)
    assert counts == {("train", False): 389, ("train", True): 28,
                      ("val", False): 97, ("val", True): 7,
                      ("test", False): 104, ("test", True): 9}
    notebook = json.loads((ROOT / "notebooks/step4_ball_colab.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")


@pytest.mark.parametrize("row", [
    "a,val,second.mp4,1,keep,4,4,4,4",  # same physical court
    "b,test,first.mp4,2,keep,4,4,4,4",  # relabeled clip
    "a,train,first.mp4,1,negative,,,,",  # conflicting annotation
    "a,train,first.mp4,2,unreviewed,,,,",
])
def test_review_rejects_leakage_and_unconfirmed_labels(tmp_path, row):
    path = tmp_path / "review.csv"
    path.write_text("court,split,clip,frame,action,x,y,w,h\n"
                    "a,train,first.mp4,1,keep,4,4,4,4\n" + row + "\n")
    with pytest.raises(ValueError):
        read_review(path)


def test_pixel_coordinates_and_explicit_negatives(tmp_path):
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    row = dict(x="10", y="20", w="8", h="6", action="add")
    _, label = sample(image, row)
    path = tmp_path / "frame.txt"
    path.write_text(label)
    assert read_target(path, 100, 50) == pytest.approx((6, 17, 14, 23))
    with pytest.raises(ValueError):
        sample(image, {**row, "x": "2"})
    with pytest.raises(ValueError):
        sample(image, {**row, "action": "negative"})
    crop, text = sample(image, {**row, "action": "background"})
    assert crop.shape == (6, 8, 3)
    assert text == ""


def test_count_duplicates_background_and_low_confidence_predictions():
    tiny = (0, 0, 9, 11)
    edge = (0, 0, 12.00000001, 11)
    metrics = summarize([(tiny, [(tiny, .60), (tiny, .80)]),
                         (None, [(tiny, .90)]), (edge, [(edge, .10)])])
    assert metrics["recall"] == .5
    assert metrics["tiny_balls"] == 1 and metrics["tiny_recall"] == 1
    assert metrics["fp_per_frame"] == pytest.approx(2 / 3)
    assert metrics["mAP50"] == pytest.approx(.5)


def test_only_improvements_on_matched_test_splits_can_pass():
    base = dict(split="test", imgsz=1312, conf=.15, frames=110, balls=100, tiny_balls=30,
                recall=.70, tiny_recall=.60, fp_per_frame=.15)
    better = dict(base, recall=.75)
    assert passes_gate(base, better)
    assert not passes_gate(base, base)
    assert not passes_gate(base, dict(better, fp_per_frame=.16))
    assert not passes_gate(base, dict(better, tiny_recall=.59))
    with pytest.raises(ValueError):
        passes_gate(base, dict(better, conf=.05))
    with pytest.raises(ValueError):
        passes_gate(dict(base, split="val"), dict(better, split="val"))
