"""Unit checks using the discovery service's job JSON fields."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import copy
import unittest

SPEC = spec_from_file_location("camera_discovery_browser",Path(__file__).with_name("camera-discovery-browser.py"))
MODULE = module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
validate = MODULE.validate_custom
BASE = "kitchen-custom-fish"
NEW = "kitchen-custom-fish-16389"
CHANGED = "kitchen-custom-fish-changed"
MISSING = "kitchen-custom-fish-missing"


def job(source="reuse"):
    cases = [dict(success=True,mode=mode) for mode in ("frozen","frozen","replanned")]
    result = dict(kind="semantic-lift",task="Pick up the fish",status="passed",failure_code=None,
                  recognition=dict(status="selected"),progress=dict(source=source,trial=0),
                  frames=[dict(time=0.,tool_yaw=0.),dict(time=1.,tool_yaw=.5)],
                  evidence=dict(identity_verified=True,selected_fixture_category="fish",lift_height_max=.1,
                                lift_terminal_hold_s=.8,bilateral_contact_s=1.,unsupported_s=.8,
                                distractor_contact=False,distractor_max_motion_m=0.),
                  revalidation=dict(passed=3,total=3,as_is=2,replanned=1,cases=cases))
    if source=="search":
        result["progress"]["trial"] = 14
        result["wrist_attempts"] = [dict(frames=result["frames"])]
    return result


class CustomFishTests(unittest.TestCase):
    def test_fresh_and_archived(self):
        self.assertEqual(validate(job("search"),NEW),"fresh")
        self.assertEqual(validate(job("search"),BASE,archived=True),"fresh")
        with self.assertRaises(AssertionError):
            validate(job("search"),CHANGED)
        with self.assertRaises(AssertionError):
            validate(job(),BASE,archived=True)

    def test_fresh_requires_real_search_attempts(self):
        for tracks in ([],[dict(frames=[dict(tool_yaw=0.)])]):
            result = job("search")
            result["wrist_attempts"] = tracks
            with self.subTest(tracks=tracks), self.assertRaises(AssertionError):
                validate(result,NEW)

    def test_reuse_accepts_both_api_revalidation_modes_without_search(self):
        self.assertEqual(validate(job(),BASE),"reuse")
        result=job()
        result["wrist_attempts"]=[]
        self.assertEqual(validate(result,NEW),"reuse")
        self.assertEqual(validate(result,CHANGED),"reuse")

    def test_reuse_requires_yaw_change_and_no_attempts_or_trials(self):
        for name,update in (
            ("constant yaw",dict(frames=[dict(tool_yaw=.5),dict(tool_yaw=.5)])),
            ("zero yaw",dict(frames=[dict(tool_yaw=0.),dict(tool_yaw=0.)])),
            ("fake attempts",dict(wrist_attempts=job("search")["wrist_attempts"])),
            ("positive trial",dict(progress=dict(source="reuse",trial=1))),
        ):
            with self.subTest(name=name), self.assertRaises(AssertionError):
                validate(dict(job(),**update),NEW)

    def test_reuse_refuses_unverified_identity_physics_and_held_replay(self):
        for key,value in (("identity_verified",False),("lift_height_max",.03),("distractor_contact",True)):
            result=job()
            result["evidence"][key]=value
            with self.subTest(key=key), self.assertRaises(AssertionError):
                validate(result,NEW)
        result=job()
        result["revalidation"]["cases"][0]["mode"]=None
        with self.assertRaises(AssertionError):
            validate(result,NEW)

    def test_base_reuse_reports_unqualified_held_starts_without_credit(self):
        result=job()
        result["revalidation"]=dict(passed=2,total=3,as_is=1,replanned=1,cases=[
            dict(success=True,mode="frozen"),dict(success=False,mode="replanned"),dict(success=True,mode="replanned")])
        result.update(status="failed",failure_code="held_starts_failed")
        self.assertEqual(validate(result,BASE),"reuse")
        for name,mutate in (
            ("credited",lambda r:r.update(status="passed",failure_code=None)),
            ("wrong failure",lambda r:r.update(failure_code="lift_short")),
            ("miscounted",lambda r:r["revalidation"].update(passed=3)),
            ("as_is counts failed case",lambda r:r["revalidation"].update(as_is=2,replanned=0)),
            ("non-bool success",lambda r:r["revalidation"]["cases"][1].update(success=None)),
            ("trial",lambda r:r["progress"].update(trial=2)),
            ("constant yaw",lambda r:r.update(frames=[dict(tool_yaw=.5),dict(tool_yaw=.5)])),
            ("unverified",lambda r:r["evidence"].update(identity_verified=False)),
        ):
            bad=copy.deepcopy(result); mutate(bad)
            with self.subTest(name=name), self.assertRaises(AssertionError):
                validate(bad,BASE)
        for other in (NEW,CHANGED):
            with self.subTest(mode=other), self.assertRaises(AssertionError):
                validate(copy.deepcopy(result),other)
        qualified=job()
        qualified.update(status="failed",failure_code="held_starts_failed")
        with self.assertRaises(AssertionError):
            validate(qualified,BASE)

    def test_missing_target_requires_absent_without_motion(self):
        result=dict(status="failed",failure_code="absent",recognition=dict(status="absent"),commanded_control_steps=0,
                    progress=dict(trial=0),frames=[],evidence=None,revalidation=dict(passed=0))
        self.assertEqual(validate(result,MISSING),"absent")
        for steps in (None,False,1):
            with self.subTest(steps=steps), self.assertRaises(AssertionError):
                validate(dict(result,commanded_control_steps=steps),MISSING)
        with self.assertRaises(AssertionError):
            validate(dict(result,frames=[{}]),MISSING)
        with self.assertRaises(AssertionError):
            validate(dict(result,failure_code="ambiguous"),MISSING)


if __name__=="__main__":
    unittest.main()
