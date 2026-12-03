import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pilot import admissible_indices, features, targets, load_pair, temper


def test_split_intervals_never_overlap_information_windows():
    times = np.repeat(np.arange(200), 2)
    valid = np.ones(len(times), dtype=bool)
    left = admissible_indices(times, valid, 0, 100, 10, 20)
    right = admissible_indices(times, valid, 100, 200, 10, 20)
    assert len(left) and len(right)
    assert times[left[-1] + 20] < 100
    assert times[right[0] - 10] >= 100
    assert left[-1] + 20 < right[0] - 10


def test_invalid_event_is_not_deleted_from_horizon_axis():
    times = np.arange(100)
    valid = np.ones(100, dtype=bool)
    valid[50] = False
    ix = admissible_indices(times, valid, 0, 100, 5, 10)
    assert not np.any((ix - 5 <= 50) & (ix + 10 >= 50))
    assert 39 in ix and 56 in ix


def test_features_are_causal_and_targets_keep_no_change():
    book = np.tile([10100, 20, 10000, 40], (120, 1))
    f, mid = features(book)
    changed = book.copy()
    changed[80:, 0] += 100
    changed[80:, 2] += 100
    later, mid_later = features(changed)
    pd.testing.assert_frame_equal(f.iloc[:80], later.iloc[:80])
    assert targets(mid, np.array([60]), 30)[0] == 1
    assert targets(mid_later, np.array([60]), 30)[0] == 2
    assert np.isclose(f.imbalance1.iloc[60], 1/3)


def test_alignment_and_execution_direction(tmp_path):
    msg_path = tmp_path / "X_message_1.csv"
    msg_path.write_text("1,1,1,30,10100,-1\n2,4,1,5,10100,-1\n3,7,0,0,-1,-1\n4,1,2,1,10000,1\n5,7,0,0,1,-1\n6,1,3,1,10000,1\n")
    book_path = tmp_path / "X_orderbook_1.csv"
    book_path.write_text("10100,30,10000,20\n10100,25,10000,20\n10100,25,10000,20\n10100,25,10000,21\n10100,25,10000,21\n10100,25,10000,22\n")
    _, _, valid, quality, _ = load_pair(msg_path, 1)
    assert quality["alignment_execution_checks"] == 1
    assert quality["alignment_mismatches"] == 0
    assert valid.tolist() == [True, True, False, False, False, True]
    book_path.write_text(book_path.read_text().replace("10100,25,10000,20\n", "10100,24,10000,20\n", 1))
    with pytest.raises(ValueError, match="Alignment"):
        load_pair(msg_path, 1)


def test_temperature_preserves_prediction_and_normalizes():
    p = np.array([[.2, .3, .5], [.8, .1, .1]])
    q = temper(p, 2)
    assert np.array_equal(q.argmax(axis=1), p.argmax(axis=1))
    assert np.allclose(q.sum(axis=1), 1)
    assert np.all(q.max(axis=1) < p.max(axis=1))
