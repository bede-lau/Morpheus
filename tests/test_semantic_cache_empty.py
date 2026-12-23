"""An empty saved record is a cache miss; anything nonempty that is not a valid skill fails closed.

`nominal_lift` receives whatever the library lookup returned. A missing library, a missing
task or an empty record all mean "nothing saved for this", and the task is searched for
afresh. A record with content that does not validate is never replayed and never quietly
replaced by a search: it is refused before any control is issued.

  "$HOME/Library/Application Support/Morpheus/mujoco-4.1.0/bin/python" -m pytest tests/test_semantic_cache_empty.py
"""
import importlib.util
import json
from pathlib import Path

import pytest

from pipeline.training import semantic_lift, semantic_model


TASK = "Pick up a mug"
SCENE = dict(seed=3, layout="tabletop", categories=None)
PROVENANCE = semantic_lift.PROVENANCE
# A unit reference vector of the model's size, so each malformed case is refused for one reason only.
UNIT = [1] + [0] * (semantic_model.EMBEDDING_SIZE - 1)
VALID = dict(provenance=PROVENANCE, task=TASK, segments=[[0, 0, 0, 0, 0, 60]], visual_reference=UNIT)
script = Path(__file__).resolve().parents[1] / "scripts" / "qualify-semantic-lift.py"
spec = importlib.util.spec_from_file_location("qualify_semantic_lift_cache", script)
qualification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qualification)


@pytest.mark.parametrize("cached", [None, {}], ids=["no record", "empty record"])
def test_nothing_saved_for_the_task_is_a_cache_miss_and_the_task_is_searched_for(monkeypatch, cached):
    monkeypatch.setattr(semantic_lift, "evaluate_current",
                        lambda *args, **kwargs: pytest.fail("an empty record must not be replayed"))
    searched = []

    def discover(task, **kwargs):
        searched.append((task, kwargs["nominal_budget"], kwargs["control_counter"]))
        return dict(success=True, segments=VALID["segments"])

    counter = semantic_lift.ControlCounter()
    monkeypatch.setattr(semantic_lift, "discover", discover)
    skill, run, source = semantic_lift.nominal_lift(TASK, SCENE, cached, control_counter=counter)
    # One fresh search, whose result is what the caller now holds as the skill.
    assert [task for task, _, _ in searched] == [TASK]
    assert searched[0][2] is counter and searched[0][1] == {}
    assert skill is run and run["success"] is True and source == "search"


@pytest.mark.parametrize("cached", [
    pytest.param({"provenance": "some-older-schema"}, id="other provenance"),
    pytest.param({"provenance": PROVENANCE}, id="no task or program"),
    pytest.param({k: v for k, v in VALID.items() if k != "visual_reference"}, id="no reference"),
    pytest.param({**VALID, "segments": []}, id="empty program"),
    pytest.param({**VALID, "segments": "not a list"}, id="program is not a list"),
    pytest.param({**VALID, "segments": [[0, 0, 0, 0, 0, 10 ** 9]]}, id="segment out of bounds"),
    pytest.param({**VALID, "task": "Pick up the unfamiliar object"}, id="task outside this skill's scope"),
    pytest.param({**VALID, "visual_reference": [1, 0, 0]}, id="reference of the wrong size"),
    pytest.param({**VALID, "visual_reference": [2, 0, 0, 0, 0, 0, 0, 0]}, id="reference not unit length"),
    pytest.param({**VALID, "visual_reference": [float("nan")] * 8}, id="reference not finite"),
    pytest.param(["not even a record"], id="list"),
    pytest.param("not even a record", id="string"),
])
def test_a_malformed_nonempty_record_fails_closed_before_any_control_is_issued(monkeypatch, cached):
    monkeypatch.setattr(semantic_lift, "discover",
                        lambda *args, **kwargs: pytest.fail("a malformed record must not be replaced by a search"))
    counter = semantic_lift.ControlCounter()
    with pytest.raises(ValueError):
        semantic_lift.nominal_lift(TASK, SCENE, cached, control_counter=counter)
    assert counter.steps == 0


@pytest.mark.parametrize("cached", [
    pytest.param({"provenance": "some-older-schema"}, id="other provenance"),
    pytest.param({**VALID, "segments": []}, id="empty program"),
    pytest.param({**VALID, "visual_reference": [1, 0, 0]}, id="reference of the wrong size"),
])
def test_the_strict_reader_still_refuses_malformed_records(cached):
    with pytest.raises(ValueError):
        semantic_lift.evaluate_current(cached, **SCENE, allow_replan=False)


def test_a_library_lookup_reports_a_miss_for_no_file_no_task_and_an_empty_record(tmp_path):
    library = tmp_path / "skills.json"
    # No library at all.
    assert semantic_lift.load_skill(library, TASK) is None
    library.write_text(json.dumps({"older": {}, "other": {"provenance": "some-older-schema", "task": TASK}}))
    # Records that are empty or from another schema are passed over, not returned and not an error.
    assert semantic_lift.load_skill(library, TASK) is None
    assert semantic_lift.load_skill(library, "Push the red block to (0.90, -0.33)") is None


def test_an_empty_record_still_reaches_the_qualification_report_as_a_fresh_search(monkeypatch, capsys, tmp_path):
    """The CLI records the nominal control count even when the search stops without a replay."""
    monkeypatch.setattr(semantic_lift, "load_skill", lambda *args: {})
    def discover(task, *, control_counter, **kwargs):
        control_counter.issued()
        return dict(success=False, frames=[], segments=[], reason="Stopped", failure_code="absent")

    monkeypatch.setattr(semantic_lift, "discover", discover)
    qualification.main(["--query", "a mug", "--skill-library", str(tmp_path / "skills.json")])
    case, = json.loads(capsys.readouterr().out)["cases"]
    assert case["source"] == "search"
    assert case["commanded_control_steps"] == case["nominal_commanded_control_steps"] == 1
    assert case["passed"] is False and case["no_motion"] is False
