"""What a room instruction may become. No simulator, camera or model is needed here."""
import json
from pathlib import Path

import pytest

from pipeline.training import task_plan as P

REQUESTS = json.loads((Path(__file__).resolve().parents[1]/"scripts/task-requests.json").read_text())


def read(text):
    try:
        return P.compact(P.parse(text))
    except (P.Clarify,P.Refuse) as exc:
        return exc.code


@pytest.mark.parametrize("text,expected",REQUESTS["development"])
def test_development_requests(text, expected):
    assert read(text)==expected


@pytest.mark.parametrize("text",[None,7,"x"*2000,"put "*200,"put the cup on the tray"+chr(0),"\u202eput the cup on the tray"])
def test_anything_else_is_refused_and_never_raises_another_error(text):
    assert read(text) in P.REASONS


def test_every_refusal_is_documented_and_says_something():
    for text,expected in REQUESTS["development"]+REQUESTS["unseen"]:
        try:
            P.parse(text)
        except (P.Clarify,P.Refuse) as exc:
            assert exc.code in P.REASONS and len(str(exc))>10


def test_order_of_words_does_not_change_the_order_of_work():
    first = read("put the cup on the book, then put the lemon beside the cup")
    for text in ("before you put the lemon beside the cup, put the cup on the book",
                 "after you put the cup on the book, put the lemon beside the cup",
                 "put the lemon beside the cup after you put the cup on the book",
                 "put the cup on the book before you put the lemon beside the cup"):
        assert read(text)==first


def test_a_plan_says_what_a_pronoun_stands_for():
    plan = P.parse("put the cup on the tray, then put the spoon beside it")
    assert plan.steps[1].said=={"reference":"it"}
    assert "beside the cup" in P.describe(plan.steps[1])


def test_proposed_steps_pass_the_same_gate():
    text = "put the cup on the tray, then put the spoon beside it"
    steps = P.parse(text).to_json()
    assert P.validate(steps,text).to_json()==steps
    def refused(change):
        proposal = json.loads(json.dumps(steps))
        change(proposal)
        with pytest.raises((P.Clarify,P.Refuse)) as caught:
            P.validate(proposal,text)
        return caught.value.code
    assert refused(lambda s:s[0].update(action="throw"))=="unsupported_action"
    assert refused(lambda s:s[0].update(target="lamp"))=="not_understood"          # not in the request
    assert refused(lambda s:s[0]["to"].update(relation="in"))=="unsupported_relation"
    assert refused(lambda s:s[0]["to"].update(reference="cup"))=="self_reference"
    assert refused(lambda s:s[0].update(force=9))=="not_understood"
    assert refused(lambda s:s.extend(s*4))=="too_many_steps"
    assert refused(lambda s:s.clear())=="not_understood"
    assert refused(lambda s:s.reverse())=="not_understood"                         # ids must follow the order of work
    for junk in (None,{},"put",[1],[{}],[None]):
        with pytest.raises((P.Clarify,P.Refuse)):
            P.validate(junk,text)
