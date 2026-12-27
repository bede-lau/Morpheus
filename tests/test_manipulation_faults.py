"""Camera faults through Discover Skills with the real policy episode: no retry, no further command, no save."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pipeline.training import grasp_model, semantic_model, semantic_owl, vision_manipulation as V
from pipeline.training.discovery_service import DiscoveryJobs
from pipeline.training.semantic_lift import ControlCounter
from pipeline.training.semantic_perception import LABEL, SemanticTracker, discover_candidates
from pipeline.training.vision_hooks import CameraFault
from tests.test_manipulation_policy import Centered

TASK = "Pick up the sponge"
SCENE = dict(seed=1,layout="tabletop",categories=("sponge",))


class Lowest(SemanticTracker):
    """Stand-in recognition: the only object on the surface. The other candidate is the resting hand."""
    def recognize(self, rgb, depth, t, camera):
        if self.selection is None:
            pick = min(discover_candidates(rgb,depth,camera),key=lambda c:c.estimate.pos_base[2])
            self.selection,self.grasp_cloud = dict(status="selected",query=self.query,branch="given"),pick.grasp_cloud
            self.selected_views,self.estimates[LABEL] = (pick.crop,*pick.context),pick.estimate


class ServiceFaultTests(unittest.TestCase):
    def setUp(self):
        def embed(crops):
            values = np.zeros((len(crops),semantic_model.EMBEDDING_SIZE))
            values[:,0] = 1.
            return values

        score = lambda crops,query:np.full(len(crops),.7)
        for module,value in ((semantic_model,SimpleNamespace(score=score,embed=embed)),
                             (semantic_owl,SimpleNamespace(score=score)),(grasp_model,Centered())):
            patcher = patch.object(module,"load",return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.jobs = DiscoveryJobs(Path(temp.name))
        self.library = self.jobs.storage/V.LIBRARY_NAME

    def vision(self, station, fault=None, break_run=0):
        """One service request. The camera of episode ``break_run`` fails in its first travel frame."""
        counter,real,calls = ControlCounter(),V.run,[]

        def run(task, **options):
            phase = dict(name="start")
            hook = None
            if fault is not None and len(calls)==break_run:
                hook = CameraFault(fault,lambda:phase["name"]=="travel",lambda:counter.steps)
            calls.append(hook)
            result = real(task,frame_hook=hook,tracker_factory=Lowest,disturb=lambda bench,data,name:phase.update(name=name),**options)
            if hook is not None:
                self.assertIsNotNone(hook.at)
                self.assertEqual(counter.steps-hook.at,0)
                self.assertFalse(result["success"])
            return result

        request = dict(SCENE,task=TASK,props=SCENE["categories"],station=station,progress={})
        result = dict(status="failed",error=None)
        with patch.object(V,"run",side_effect=run):
            self.jobs._vision(request,result,check=lambda:True,set_progress=lambda p:None,control_counter=counter)
        return result,calls

    def test_a_fault_ends_a_fresh_run_and_a_saved_replay_without_a_retry_or_a_save(self):
        for station in V.STATIONS:
            self.library.unlink(missing_ok=True)
            with self.subTest(station=station):
                result,calls = self.vision(station)
                self.assertEqual((result["status"],len(calls)),("passed",5),(result.get("failure_code"),result["error"]))
                saved = self.library.read_bytes()
                for fault in ("black_rgb","zero_time","half_nan_depth"):
                    result,calls = self.vision(station,fault)
                    self.assertEqual((result["status"],result["source"],len(calls)),("failed","saved_policy",1))
                    self.assertIn(result["failure_code"],("blind","stale_observation","invalid_observation"))
                    self.assertTrue(result["perception"]["blind"])
                    self.assertEqual(self.library.read_bytes(),saved)
                self.library.unlink()
                for fault in ("black_rgb","zero_time","half_nan_depth"):
                    result,calls = self.vision(station,fault)
                    self.assertEqual((result["status"],result["source"],len(calls)),("failed","vision_policy",1))
                    self.assertFalse(self.library.exists())

    def test_a_fault_in_a_held_start_or_the_save_replay_saves_nothing(self):
        for fault in ("black_rgb","zero_time","half_nan_depth"):
            with self.subTest(fault=fault):
                result,calls = self.vision("kitchen",fault,break_run=2)
                self.assertEqual(len(calls),3)      # the third start never runs
                self.assertEqual((result["status"],result["failure_code"]),("failed","held_starts_failed"))
                self.assertFalse(self.library.exists())
        result,_ = self.vision("kitchen","black_rgb",break_run=4)
        self.assertEqual((result["status"],result["failure_code"]),("failed","invalid_observation"))
        self.assertEqual(result["save_replay"]["failure_code"],"invalid_observation")
        self.assertFalse(self.library.exists())


if __name__=="__main__":
    unittest.main()
