"""Exercise exposure-by-exposure inspection diagnostics with synthetic RGB-D."""

import pytest
import test_inventory_replay as replay
from hypothesis import given
from hypothesis import strategies as st


def _row(pairs):
    return {
        "pairs": [list(p) for p in pairs],
        "persistent": len(pairs),
        "moved": sum(i < 80 for i, _ in pairs),
    }


def test_unchanged_totals_can_conceal_changed_objects():
    pairs = [{(0, 1), (80, 2)}, {(79, 3), (80, 2)}, {(0, 1), (81, 4)}]
    metrics = replay.api["_trajectory"](list(map(_row, pairs)))
    assert metrics["persistent_by_return"] == [2, 2, 2]
    assert metrics["moved_by_return"] == [1, 1, 1]
    a, b = metrics["return_transitions"]
    assert a["retained"] == a["lost"] == a["gained"] == 1
    assert a["moved_lost"] == a["moved_gained"] == 1
    assert a["regained"] == a["moved_regained"] == 0
    assert b["lost"] == b["gained"] == 2
    assert b["regained"] == b["moved_regained"] == 1
    assert metrics["first_to_final"] == {
        "retained": 1,
        "lost": 1,
        "gained": 1,
        "moved_retained": 1,
        "moved_lost": 0,
        "moved_gained": 0,
    }


@pytest.mark.parametrize("case", ["single", "occluded", "conflict"])
def test_strict_prefix_grades_and_final_gate(monkeypatch, tmp_path, case):
    conflicting_next_view = False
    original_render = replay._render

    class Query(replay.api["PersistentPreview"]):
        def __call__(self, seq, frame):
            nonlocal conflicting_next_view
            report = super().__call__(seq, frame)
            stamp = frame["stamp"]
            if case == "conflict" and stamp == 7:
                conflicting_next_view = True
            if stamp >= 7:
                if case == "single":
                    report.pop("inspection_pose", None)
                else:
                    requested = frame["world_from_camera"].copy()
                    requested[0, 3] += 0.005
                    report["inspection_pose"] = requested
                if case == "occluded" and stamp == 8 and report["regions"]:
                    # An anonymous competing box prevents a verified match
                    # on this frame only. It does not create an ID conflict.
                    report["regions"].append(
                        dict(report["regions"][0], preview_id=None)
                    )
            return report

    def render(*args, **kwargs):
        nonlocal conflicting_next_view
        sample = original_render(*args, **kwargs)
        # The first requested view has a conflicting ray. This invalidates
        # later matches without changing what was verified at stamp 7.
        if conflicting_next_view and args[1] == "after":
            kwargs["owner_maps"][args[2]].fill(1)
            conflicting_next_view = False
        return sample

    monkeypatch.setitem(replay.env, "PersistentPreview", Query)
    monkeypatch.setattr(replay, "_render", render)
    result = replay._run(monkeypatch, tmp_path)
    counts = {"single": [1], "occluded": [1, 0, 1, 1], "conflict": [1, 0, 0, 0]}[case]
    assert result["passed"] is (case != "conflict")
    assert result["persistent_by_return"] == result["moved_by_return"] == counts
    assert len(result["return_transitions"]) == result["follow_ups"] == len(counts) - 1
    assert result["first_shifted"] == result["first_shifted_moved"] == counts[0]
    assert result["persistent"] == result["moved"] == counts[-1]
    assert result["first_to_final"]["lost"] == int(case == "conflict")
    if case == "occluded":
        assert result["return_transitions"][1]["moved_regained"] == 1
    elif case == "conflict":
        assert result["identity_error_ids"] == [1]


@given(st.lists(st.sets(st.integers(72, 88)), min_size=1, max_size=4))
def test_all_losses_and_gains_reconcile(slots):
    reports = [_row({(i, 300 - i) for i in row}) for row in slots]
    metrics = replay.api["_trajectory"](reports)
    for i, delta in enumerate(metrics["return_transitions"]):
        for prefix, field in (
            ("", "persistent_by_return"),
            ("moved_", "moved_by_return"),
        ):
            before, after = metrics[field][i : i + 2]
            retained = delta[prefix + "retained"]
            assert before == retained + delta[prefix + "lost"]
            assert after == retained + delta[prefix + "gained"]
            assert 0 <= delta[prefix + "regained"] <= delta[prefix + "gained"]
