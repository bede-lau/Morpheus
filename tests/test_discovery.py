import json
from itertools import repeat
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pipeline.training import discovery
from pipeline.training.discovery_goals import at, avoid, compile_goals, in_region, left_of, row, separate, violations
from pipeline.training.discovery_physics import Bench, mj
from pipeline.training.discovery_rooms import ROOMS
from pipeline.training.discovery_search import optimize


EXAMPLES = (
    ("kitchen", [at("red", (.90, -.33), .042)]),
    ("kitchen", [left_of("blue", "red", .12)]),
    ("kitchen", [row(("red", "green", "blue"), "x", .10)]),
    ("kitchen", [at("red", (1.20, -.10), .042), avoid((1.09, -.266, 1.16, -.145))]),
    ("workshop", [in_region("puck", "bin"), avoid((.69, .425, .88, .46))]),
    ("studio", [in_region("cylinder", "zone"), left_of("cylinder", "box", .12)]),
)
COMBINED = [at("red", (.90, -.33), .042), separate("red", "blue", .27)]
NOVEL = [at("red", (.89, -.34), .042), separate("red", "blue", .275)]
RELATION = [left_of("red","blue",.27)]
QUALIFIED = (EXAMPLES[0], ("kitchen",COMBINED), ("kitchen",NOVEL),
             EXAMPLES[-1], ("kitchen",RELATION), EXAMPLES[4])


class DiscoveryGoalsTest(unittest.TestCase):
    def test_goal_semantics(self):
        scene = ROOMS["kitchen"]
        goals = [row(["red","green","blue"],"y",.12), separate("red","blue",.24),
                 left_of("red","cylinder",.11), in_region("cylinder",(1.06,-.44,1.31,-.31))]
        positions = {"red":(.9,-.46), "green":(.9,-.34), "blue":(.9,-.22), "cylinder":(1.17,-.38)}
        norm = compile_goals(scene,goals)[0]
        self.assertEqual(norm,compile_goals(scene,list(reversed(goals)))[0])
        ok,error = violations(scene,norm,positions)
        self.assertTrue(ok)
        self.assertAlmostEqual(error,0.)
        positions["green"] = (1.2,-.34)
        self.assertFalse(violations(scene,norm,positions)[0])

    def test_invalid_goal_fails_before_simulation(self):
        cases = [
            ([at("red",(9,2))], "off the support"),
            ([at("red",(.80,-.36))], "certified tool"),
            ([at("red",(1.12,-.20))], "blocked"),
            ([at("red",(.91,-.43)),at("red",(1.30,-.43))], "contradictory"),
            ([left_of("red","blue",.75)], "separation exceeds"),
            ([at("missing",(.93,-.39))], "object name"),
            ([at("red",(.93,-.39),float("nan"))], "invalid goal"),
        ]
        with patch.object(discovery,"Bench",side_effect=AssertionError("should not simulate")):
            for goals, message in cases:
                with self.subTest(goals=goals), self.assertRaisesRegex(ValueError,message):
                    discovery.discover("kitchen",goals,observation="state")


class DiscoveryPhysicsTest(unittest.TestCase):
    def test_distinct_real_scenes_and_no_attachment(self):
        for name, scene in ROOMS.items():
            with self.subTest(room=name):
                bench = Bench(scene,*compile_goals(scene,[at(scene.objects[0].name,scene.objects[0].xy)]))
                model = bench.model
                self.assertEqual((model.neq,model.nmocap,model.nmesh,model.nu), (0,0,0,17))
                self.assertEqual(len(bench.links),13)
                self.assertGreater(model.body("pelvis").mass[0],17)
                data,_,target = bench._reset(None)
                np.testing.assert_allclose(data.xmat[bench.pelvis].reshape(3,3)[:,0],[-1.,0.,0.],atol=1e-8)
                np.testing.assert_allclose(data.geom_xpos[bench.tip],target,atol=1e-8)
                self.assertGreater(data.xaxis[model.joint("tool_x").id,0],.999)
                self.assertGreater(data.xaxis[model.joint("tool_y").id,1],.999)
                self.assertAlmostEqual(model.geom("support").friction[0],scene.friction)
                for obj in scene.objects:
                    self.assertEqual(model.joint(f"{obj.name}_free").type[0],mj.mjtJoint.mjJNT_FREE)
                    self.assertAlmostEqual(model.body(obj.name).mass[0],obj.mass)
                baseline = bench.execute([])
                self.assertTrue(baseline["metrics"]["terminal"])
                self.assertFalse(baseline["success"])
                self.assertEqual(baseline["metrics"]["contact_steps"],0)
        self.assertEqual(len({(r.height,r.friction) for r in ROOMS.values()}),3)

    def test_cancellation_during_physics_and_progress(self):
        checks = iter([True]*4+[False])
        value = discovery.discover(*EXAMPLES[0],budget=3,check=lambda: next(checks),observation="state")
        self.assertEqual((value["status"],value["reason"]),("failed","cancelled"))
        callbacks = []
        value = discovery.discover(*EXAMPLES[0],budget=4,progress=callbacks.append,
                                   check=lambda: len(callbacks)<2,observation="state")
        self.assertEqual(value["reason"],"cancelled")
        self.assertEqual([x["trial"] for x in callbacks],[1,2])
        json.dumps(callbacks,allow_nan=False)
        with self.assertRaisesRegex(RuntimeError,"caller cancelled"):
            def abort():
                raise RuntimeError("caller cancelled")
            discovery.discover(*EXAMPLES[0],budget=1,check=abort,observation="state")


class DiscoverySearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = [discovery.discover(room,goals,observation="state") for room,goals in EXAMPLES]

    def test_six_examples_and_validated_failure_paths(self):
        for i, ((room,goals),result) in enumerate(zip(EXAMPLES,self.results)):
            with self.subTest(example=i+1):
                json.dumps(result,allow_nan=False)
                self.assertLessEqual(result["trials"],discovery.DEFAULT_BUDGET)
                if result["status"]=="passed":
                    replay = discovery.replay(room,result,record=True)
                    self.assertTrue(replay["success"],replay["metrics"])
                    self.assertEqual({obj["name"]:obj["pos"] for obj in replay["frames"][-1]["objects"]},
                                     replay["metrics"]["final"])
                    self.assertGreaterEqual(replay["metrics"]["settled_seconds"],.15)
                    self.assertTrue(violations(ROOMS[room],goals if i not in (4,5) else result["goals"],
                                               replay["metrics"]["final"])[0])
                else:
                    self.assertIn(result["reason"],("budget_exhausted","cpu_limit"))
                    self.assertGreater(len(result["frames"]),0)

    def test_cem_draws_follow_elites_even_with_unlimited_waypoints(self):
        def draws(direction):
            proposals = ([(x,0.,0.,0.,0.,70)]*3 for x in repeat(.55*direction))
            seen = []
            def run(plan):
                seen.append(np.array(plan))
                return dict(success=False,score=direction*sum(s[0] for s in plan),metrics={"steps":1})
            optimize(run,rng=np.random.default_rng(0),budget=26,proposals=proposals)
            return seen[4],seen[24]
        before,after = draws(1)
        other_before,other_after = draws(-1)
        np.testing.assert_array_equal(before,other_before)
        self.assertGreater(after[:,0].mean()-other_after[:,0].mean(),.45)

    def test_runs_have_different_lengths_and_motion_directions(self):
        programs = [discovery.discover(room,goals,seed=seed,observation="state") for room,goals in (EXAMPLES[0],EXAMPLES[-1],EXAMPLES[4])
                    for seed in range(5)]
        self.assertTrue(all(p["status"]=="passed" for p in programs))
        self.assertGreater(len({len(p["segments"]) for p in programs}),1)
        simple, studio = programs[0],programs[5]
        p = np.subtract(simple["metrics"]["final"]["red"][:2],ROOMS["kitchen"].objects[0].xy)
        q = np.subtract(studio["metrics"]["final"]["cylinder"][:2],ROOMS["studio"].objects[0].xy)
        self.assertLess(p[0],-.018)
        self.assertGreater(q[1],.05)
        self.assertLess(np.dot(p,q)/(np.linalg.norm(p)*np.linalg.norm(q)),.75)

    def test_unseen_combination_from_scratch_and_clause_order(self):
        room = ROOMS["kitchen"]
        initial = {o.name:o.xy for o in room.objects}
        self.assertFalse(violations(room,COMBINED,initial)[0])
        with patch.object(discovery,"load_skill",side_effect=AssertionError("not a from-scratch search")):
            a = discovery.discover("kitchen",COMBINED,budget=120,observation="state")
            b = discovery.discover("kitchen",COMBINED[::-1],budget=120,observation="state")
        self.assertEqual(a["status"],"passed")
        self.assertEqual(a,b)
        self.assertTrue(violations(room,COMBINED,a["metrics"]["final"])[0])

    def test_unseen_combinations_displace_two_objects_with_grown_programs(self):
        cases = (
            ("studio",[in_region("cylinder","zone"),at("box",(1.70,-.25),.042)],0),
            ("kitchen",[at("red",(.88,-.34),.042),at("blue",(1.30,-.36),.042)],1),
        )
        for room,goals,seed in cases:
            with self.subTest(room=room), patch.object(discovery,"load_skill",side_effect=AssertionError("not cold")):
                scene = ROOMS[room]
                normalized = compile_goals(scene,goals)[0]
                initial = {o.name:o.xy for o in scene.objects}
                for goal in normalized:
                    self.assertFalse(violations(scene,[goal],initial)[0])
                    if goal["kind"] == "at":
                        minimum = math.dist(initial[goal["obj"]],goal["xy"])-goal["tol"]
                    else:
                        minimum = violations(scene,[goal],initial)[1]
                    self.assertGreater(minimum-np.sqrt(2)*scene.jitter,.02)
                skill = discovery.discover(room,goals,seed=seed,observation="state")
                self.assertEqual(skill["status"],"passed",skill["metrics"])
                self.assertGreater(len(skill["segments"]),3)
                held = discovery.revalidate(room,skill,goals,starts=3,seed=907)
                self.assertEqual(held["passed"],3,held)
                for result in (skill,*held["cases"]):
                    for goal in normalized:
                        self.assertGreater(result["metrics"]["displacement"][goal["obj"]],.02)
                        self.assertTrue(violations(scene,[goal],result["metrics"]["final"])[0])

    def test_qualified_prompts_across_cold_seeds_and_unseen_starts(self):
        for room,goals in QUALIFIED:
            for seed in range(5):
                with self.subTest(room=room,goals=goals,seed=seed):
                    skill = discovery.discover(room,goals,seed=seed,observation="state")
                    self.assertEqual(skill["status"],"passed",skill.get("metrics"))
                    report = discovery.revalidate(room,skill,goals,starts=3,seed=907)
                    self.assertEqual((report["passed"],report["total"]),(3,3),report)
                    self.assertEqual(report["as_is"]+report["replanned"],3)
                    for case in report["cases"]:
                        self.assertGreaterEqual(case["metrics"]["settled_seconds"],.15)
                        self.assertTrue(violations(ROOMS[room],skill["goals"],case["metrics"]["final"])[0])
                        if room=="workshop":
                            self.assertTrue(case["metrics"]["avoided"])
                            self.assertEqual(case["metrics"]["tool_fixture_steps"],0)
                            self.assertGreater(case["metrics"]["displacement"]["puck"],.02)

    def test_replay_is_actuator_only_and_records_at_twenty_hz(self):
        previous = None
        real_step = mj.mj_step

        def guard(model,data):
            nonlocal previous
            if previous is not None:
                np.testing.assert_array_equal(data.qpos,previous[0])
                np.testing.assert_array_equal(data.qvel,previous[1])
            self.assertFalse(data.qfrc_applied.any())
            self.assertFalse(data.xfrc_applied.any())
            self.assertEqual(model.nmocap,0)
            real_step(model,data)
            previous = data.qpos.copy(), data.qvel.copy()

        with patch.object(mj,"mj_step",guard):
            run = discovery.replay("kitchen",self.results[0],record=True)
        self.assertTrue(run["success"],run["metrics"])
        self.assertGreater(run["metrics"]["contact_steps"],0)
        self.assertGreaterEqual(run["metrics"]["settled_seconds"],.15)
        frames = run["frames"]
        np.testing.assert_allclose([f["time"] for f in frames],np.arange(len(frames))*.05)
        self.assertEqual({o["name"] for o in frames[-1]["objects"]},{"red","green","blue","cylinder"})
        for f in frames:
            self.assertEqual(sum(g["type"]=="mesh" for g in f["geoms"]),13)
            self.assertTrue(all(math.isclose(np.linalg.norm(g["quat"]),1.) for g in f["geoms"]))
        json.dumps(run,allow_nan=False)

    def test_randomized_targets_and_unseen_starts(self):
        for seed in (3,17,101):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                goal = at("red",(.90+rng.uniform(-.004,.004),-.33+rng.uniform(-.004,.004)),.047)
                out = discovery.discover("kitchen",[goal],seed=0,budget=110,observation="state")
                self.assertEqual(out["status"],"passed",out.get("metrics"))
                self.assertTrue(discovery.replay("kitchen",out)["success"])
        result = discovery.revalidate("kitchen",self.results[0],EXAMPLES[0][1],starts=3,seed=907)
        self.assertEqual(len({case["start_seed"] for case in result["cases"]}),3)
        self.assertEqual(result["passed"],3,result)
        cancelled = discovery.revalidate("kitchen",self.results[0],EXAMPLES[0][1],starts=2,seed=10,check=lambda: False)
        self.assertFalse(cancelled["success"])
        self.assertTrue(cancelled["cancelled"])

    def test_persist_and_re_simulate_before_use(self):
        skill = self.results[0]
        with TemporaryDirectory() as directory:
            file = Path(directory)/"skills.json"
            discovery.save_skill(file,skill)
            loaded = discovery.load_skill(file,"kitchen",EXAMPLES[0][1],observation="state")
            self.assertEqual(loaded,skill)
            self.assertTrue(discovery.replay("kitchen",loaded)["success"])
            replay = discovery.replay("kitchen",loaded,record=True)
            last = replay["frames"][-1]
            self.assertEqual(last["progress"],1.)
            self.assertEqual({obj["name"]:obj["pos"] for obj in last["objects"]},replay["metrics"]["final"])
            no_op = dict(skill,segments=[[0.,0.,0.,0.,0.,40]])
            with self.assertRaisesRegex(ValueError,"safe re-simulation"):
                discovery.save_skill(file,no_op)
            bad = dict(skill,segments=[[2.,0.,0.,0.,0.,40]])
            with self.assertRaisesRegex(ValueError,"exceeds bounds"):
                discovery.replay("kitchen",bad)
            key = discovery.skill_key("kitchen",EXAMPLES[0][1])
            persisted = json.loads(file.read_text())
            persisted["skills"][key]["provenance"]["schema"] = 1
            file.write_text(json.dumps(persisted))
            self.assertIsNone(discovery.load_skill(file,"kitchen",EXAMPLES[0][1],observation="state"))
            file.write_text(json.dumps({"schema":1,"skills":{"old":skill}}))
            self.assertIsNone(discovery.load_skill(file,"kitchen",EXAMPLES[0][1],observation="state"))
            discovery.save_skill(file,skill)
            self.assertEqual(discovery.load_skill(file,"kitchen",EXAMPLES[0][1],observation="state"),skill)


if __name__=="__main__":
    unittest.main()
