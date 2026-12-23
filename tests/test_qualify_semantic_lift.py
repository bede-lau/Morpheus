import importlib.util
import json
from pathlib import Path

import pytest

from pipeline.training import semantic_lift


script = Path(__file__).resolve().parents[1]/"scripts"/"qualify-semantic-lift.py"
spec = importlib.util.spec_from_file_location("qualify_semantic_lift",script)
qualification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qualification)


@pytest.mark.parametrize(("failure","steps"),[("blind",60),("blind",0),("absent",0)])
def test_cli_uses_control_count_even_without_replay(monkeypatch,capsys,tmp_path,failure,steps):
    monkeypatch.setattr(semantic_lift,"load_skill",lambda *args:{})

    def discover(task,*,control_counter,**kwargs):
        for _ in range(steps):
            control_counter.issued()
        return dict(success=False,frames=[],segments=[],reason="Stopped",failure_code=failure)

    monkeypatch.setattr(semantic_lift,"discover",discover)
    qualification.main(["--query","a mug","--skill-library",str(tmp_path/"skills.json")])
    report = json.loads(capsys.readouterr().out)
    case, = report["cases"]
    assert case["commanded_control_steps"]==case["nominal_commanded_control_steps"]==steps
    assert report["commanded_control_steps"]==steps and case["no_motion"]==(steps==0)
