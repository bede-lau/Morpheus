"""Bundles made from real networks for the real rigs. The networks are untrained, so no weights are needed."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from pipeline.training import bundle_model as M, grasp_model, policy_bundle as B, robots
from tests.bundle_fixtures import digest

ROOT = Path(__file__).resolve().parents[1]


def refusal(action, *args, **kwargs):
    try:
        action(*args,**kwargs)
    except B.Refused as exc:
        return exc.code
    return None


class Real(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        torch.manual_seed(0)
        cls.states = [grasp_model.network().state_dict() for _ in range(2)]
        cls.scene = M.standin_scene()
        cls.facts,cls.data = {},{}
        for name in robots.NAMES:
            try:
                rig = robots.get(name).rig
                cls.facts[name] = M.receiver_profile(name,cls.scene["digest"])
            except grasp_model.ModelMissing:
                continue
            grasp_model.save(cls.states,{},file=cls.folder/f"{name}.pt",rig=rig)
            cls.data[name] = M.build(cls.facts[name],cls.folder/f"{name}.pt",name=name,version=1,scene=cls.scene,
                                     promotion=M.standin_promotion(name))

    def test_the_facts_name_every_actuator_in_command_order(self):
        joints = self.facts["g1"]["robot"]["joints"]
        self.assertEqual([j["name"] for j in joints[:5]],["manip_x","manip_y","manip_z","jaw_left","jaw_right"])
        self.assertEqual([(j["unit"],j["max_rate"]) for j in (joints[0],joints[3],joints[-1])],[("m",.45),("m",.12),("rad",round(2*np.pi,15))])
        if "so101" in self.facts:
            from pipeline.training.so101_rig import JOINTS
            self.assertEqual([j["name"] for j in self.facts["so101"]["robot"]["joints"]],list(JOINTS))
            self.assertNotEqual(self.facts["so101"]["robot"]["rig"],self.facts["g1"]["robot"]["rig"])

    def test_a_loaded_scorer_gives_the_trained_scores(self):
        import torch
        for name,data in self.data.items():
            bundle = B.read(data)
            M.probe(bundle)
            back = M.load_model(bundle)
            self.assertEqual(back.rig,robots.get(name).rig)
            for a,b in zip(back.states(),self.states):
                self.assertTrue(all(torch.equal(a[k],b[k]) for k in b))

    def test_a_checkpoint_cannot_be_relabelled_for_another_hand(self):
        if "so101" not in self.facts:
            self.skipTest("the SO-101 model is not installed")
        self.assertEqual(refusal(M.build,self.facts["so101"],self.folder/"g1.pt",name="so101",version=1,
                                 scene=self.scene,promotion=M.standin_promotion("so101")),"wrong_robot")

    def test_current_weights_must_identify_the_hand(self):
        import torch
        path = self.folder/"unknown.pt"
        torch.save(dict(version=grasp_model.VERSION,members=self.states),path)
        self.assertEqual(refusal(M.build,self.facts["g1"],path,name="g1",version=1,
                                 scene=self.scene,promotion=M.standin_promotion("g1")),"wrong_robot")

    def test_first_generation_weights_use_the_original_probe(self):
        import torch
        from pipeline.training import grasp_model_v1
        path = self.folder/"legacy.pt"
        torch.save(dict(version=1,members=[grasp_model_v1.network().state_dict()]),path)
        bundle = B.read(M.build(self.facts["g1"],path,name="g1",version=1,scene=self.scene,
                                promotion=M.standin_promotion("g1")))
        M.probe(bundle)
        self.assertEqual(M.load_model(bundle).version,1)

    def test_changed_weights_fail_the_probe(self):
        bundle = B.read(self.data["g1"])
        tensors = {k:v.copy() for k,v in B.tensors_from_bytes(bundle.members[B.WEIGHTS]).items()}
        tensors["0.head.3.bias"] += 1
        changed = B.tensors_to_bytes(tensors)
        self.assertEqual(refusal(M.probe,B.Bundle("",bundle.manifest,{**bundle.members,B.WEIGHTS:changed})),"probe_failed")
        del tensors["0.head.3.bias"]
        self.assertEqual(refusal(M.probe,B.Bundle("",bundle.manifest,{**bundle.members,B.WEIGHTS:B.tensors_to_bytes(tensors)})),"bad_weights")

    def test_the_probe_runs_in_its_own_process(self):
        self.assertIsNone(refusal(M.probe_apart,B.read(self.data["g1"])))

    def test_the_robots_do_not_accept_each_others_bundles(self):
        if len(self.data)<2:
            self.skipTest("the SO-101 model is not installed")
        now = B.read(self.data["g1"]).manifest["created"]
        for mine,other in (("g1","so101"),("so101","g1")):
            B.check_fit(B.read(self.data[mine]),self.facts[mine],now=now,allow_standins=True)
            self.assertEqual(refusal(B.check_fit,B.read(self.data[other]),self.facts[mine],now=now,allow_standins=True),"wrong_robot")

    def test_a_clean_receiver_checks_a_bundle_offline(self):
        """A new store, no network, and neither the simulator nor the learning framework in the receiver's own process."""
        store = self.folder/"clean"
        store.mkdir()
        (store/"receiver.json").write_text(json.dumps(self.facts["g1"]))
        (self.folder/"g1.bundle").write_bytes(self.data["g1"])
        script = """
import sys
from pipeline.training import bundle_receiver as R
from pipeline.training.bundle_model import probe_apart
data = open(sys.argv[2],"rb").read()
r = R.open_receiver(sys.argv[1],probe=probe_apart,allow_standins=True)
r.begin(sys.argv[3],len(data))
for i in range(0,len(data),500000):
    r.chunk(sys.argv[3],i,data[i:i+500000])
print(r.verify(sys.argv[3]),r.activate(sys.argv[3],"Ada"),r.state,sorted({"torch","mujoco"}&set(sys.modules)))
"""
        command = [sys.executable,"-c",script,str(store),str(self.folder/"g1.bundle"),digest(self.data["g1"])]
        if sys.platform=="darwin":      # the system itself refuses every connection
            command = ["/usr/bin/sandbox-exec","-p","(version 1)(allow default)(deny network*)",*command]
        done = subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=120)
        self.assertEqual(done.stdout.strip(),"1 1 DISARMED []",done.stderr[-2000:])


if __name__=="__main__":
    unittest.main()
