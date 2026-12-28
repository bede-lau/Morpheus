"""Discover Skills with the vision policy: routing, progress, held starts and saved skills."""
import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from pipeline.training import semantic_lift, vision_manipulation as V
from pipeline.training.carry_monitor import LOST
from pipeline.training.discovery_service import DiscoveryJobs, register_discovery, run_busy
from pipeline.training.grasp_model import ModelMissing
from pipeline.training.policy_interface import Done, Setpoint, Stop
from pipeline.training.policy_rig import G1
from test_manipulation_policy import episode

PREFIX = "/api/training/discovery"


CLEAN = dict(distractor_contact=False,distractor_max_motion_m=.001)
CONTACT = dict(CLEAN,distractor_contact=True)
MOTION = dict(CLEAN,distractor_max_motion_m=.02)
UNVERIFIED = dict(distractor_contact=None,distractor_max_motion_m=None,association_unverified=True)


def outcome(code=None, steps=10, evidence=CLEAN):
    return dict(task="Pick up the cup",success=code is None,failure_code=code,reason=code,frames=[],evidence=evidence,mode="policy",
                attempts=[dict(outcome=code)],recoveries=[],commanded_control_steps=steps)


class VisionPolicyServiceTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.jobs = DiscoveryJobs(Path(self.temp.name))

        @web.middleware
        async def errors(request, handler):
            try:
                return await handler(request)
            except ValueError as exc:
                return web.json_response({"error":str(exc)},status=400)

        app = web.Application(middlewares=[errors])
        register_discovery(app,"/api/training",self.jobs,asyncio.Lock(),lambda:run_busy({},self.jobs))
        self.client = TestClient(TestServer(app))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.jobs.shutdown()
        await self.client.close()

    async def job(self, task="Pick up the cup", **options):
        response = await self.client.post(PREFIX,json={**dict(room="kitchen",task=task,controller="vision"),**options})
        self.assertEqual(response.status,202,await response.text())
        ident = (await response.json())["id"]
        await self.jobs.task
        return await (await self.client.get(PREFIX+"/"+ident)).json()

    async def test_requests_are_validated_before_a_job_starts(self):
        base = dict(room="kitchen",task="Pick up the cup")
        for request in (dict(base,controller="magic"),dict(base,station="workshop"),
                        dict(base,controller="vision",station="moon"),
                        dict(base,robot="so101"),dict(base,controller="vision",robot="roomba"),
                        dict(base,task="Move the cup to the left"),
                        dict(base,task="Open the cupboard to 55 degrees",controller="vision"),
                        dict(base,controller="vision",room="studio")):
            self.assertEqual((await self.client.post(PREFIX,json=request)).status,400,request)
        self.assertIsNone(self.jobs.current)

    async def test_search_stays_the_default(self):
        with patch.object(self.jobs,"_semantic") as search, patch.object(self.jobs,"_vision") as vision:
            await self.client.post(PREFIX,json=dict(room="kitchen",task="Pick up the cup"))
            await self.jobs.task
        search.assert_called_once()
        vision.assert_not_called()

    async def test_four_camera_episodes_fit_the_time_limit(self):
        clock,allowed = [0.],[]

        def slow(run, result, *, check, **_):
            clock[0] = 200.          # past the search limit, on a busy machine
            allowed.append(check())
            result.update(status="passed",error=None)

        with patch("pipeline.training.discovery_service.time.monotonic",lambda:clock[0]), \
                patch.object(self.jobs,"_vision",side_effect=slow):
            self.assertEqual((await self.job())["status"],"passed")
        self.assertEqual(allowed,[True])

    async def test_a_skill_is_saved_only_after_three_unseen_starts(self):
        for failures,status in ((0,"passed"),(1,"failed")):
            with self.subTest(failures=failures):
                poses = []

                def run(task, *, skill=None, pose_seed=None, progress=None, **scene):
                    if progress:
                        progress(dict(stage="policy",phase="lift",trial=1,budget=4,best=None,segments=None))
                    if pose_seed is not None:
                        poses.append(pose_seed)
                    self.assertEqual(scene["station"],"workshop")
                    return outcome("slip" if pose_seed is not None and len(poses)<=failures else None)

                with patch.object(V,"run",side_effect=run), patch.object(V,"load_skill",return_value=None), \
                        patch.object(V,"save_skill") as save:
                    job = await self.job("Move the cup to the left",station="workshop")
                self.assertEqual(len(poses),3)
                self.assertEqual(job["status"],status)
                self.assertEqual(save.call_count,int(not failures))
                self.assertEqual((job["controller"],job["source"]),("vision","vision_policy"))
                self.assertEqual([g["type"] for g in job["goals"]],["lift","place"])
                self.assertEqual(job["commanded_control_steps"],0)

    async def test_the_chosen_robot_runs_every_episode_and_owns_the_skill(self):
        for robot in ("g1","so101"):
            with self.subTest(robot=robot):
                used,options = [],{} if robot=="g1" else dict(robot=robot)

                def run(task, **scene):
                    used.append(scene["robot"])
                    return outcome()

                with patch.object(V,"run",side_effect=run), patch.object(V,"load_skill",return_value=None) as load, \
                        patch.object(V,"save_skill"):
                    job = await self.job(**options)
                self.assertEqual(used,[robot]*4)
                self.assertEqual(load.call_args.args[2],robot)
                self.assertEqual(job["robot"],robot)

    async def test_a_saved_skill_runs_first_and_only_a_failed_grasp_starts_over(self):
        for code,runs,source in ((None,1,"saved_policy"),("missed",2,"vision_policy"),("loose",2,"vision_policy"),
                                 *((c,1,"saved_policy") for c in ("absent","blind","distractor_contact","slipped","slip",
                                                                  "lift_short",*sorted(LOST)))):
            with self.subTest(code=code):
                nominal = []

                def run(task, *, skill=None, pose_seed=None, **_):
                    if pose_seed is None:
                        nominal.append(skill)
                        return outcome(code if skill is not None else None)
                    return outcome()

                with patch.object(V,"run",side_effect=run), \
                        patch.object(V,"load_skill",return_value=dict(task="Pick up the cup")), \
                        patch.object(V,"save_skill") as save:
                    job = await self.job()
                self.assertEqual((len(nominal),job["source"]),(runs,source))
                self.assertEqual(job["status"],"passed" if code in (None,"missed","loose") else "failed")
                self.assertEqual(save.call_count,int(code in ("missed","loose")))

    async def test_missing_weights_fail_plainly_without_falling_back(self):
        with patch.object(V,"load_skill",return_value=None), patch.object(semantic_lift,"nominal_lift") as search, \
                patch.object(V.grasp_model,"load",side_effect=ModelMissing("Grasp weights are missing.")):
            job = await self.job()
        self.assertEqual((job["status"],job["error"]),("failed","Grasp weights are missing."))
        self.assertEqual(job["commanded_control_steps"],0)
        search.assert_not_called()

    async def test_missing_or_wrong_weights_refuse_every_lift_move_and_placement_in_one_sentence(self):
        """The real loader with the app's own path. The scene may be built, but no command is sent."""
        folder = Path(self.temp.name)/"weights"
        folder.mkdir()
        file,old = folder/"grasp-v2.pt",folder/"old.pt"
        import torch
        torch.save(dict(version=1,members=[],rig=G1.name),old)
        with patch.object(V.grasp_model,"ROOT",folder), patch.dict("os.environ"), patch.object(V,"run_episode") as motion:
            for content,chosen,words in ((None,False,"are missing"),(b"cut off",False,"are not the tested ones"),
                                         (old.read_bytes(),False,"are not the tested ones"),
                                         (b"cut off",True,"are damaged"),(old.read_bytes(),True,"belong to an older version")):
                file.unlink(missing_ok=True)
                if content is not None:
                    file.write_bytes(content)
                os.environ.pop("MORPHEUS_GRASP_MODEL",None)
                if chosen:
                    os.environ["MORPHEUS_GRASP_MODEL"] = str(file)
                V.grasp_model._load.cache_clear()
                for task in ("Pick up the cup","Move the cup to the left","Put the cup beside the sponge","Move the cup to the left, then pick up the sponge"):
                    with self.subTest(words=words,task=task):
                        # The page sends placements and several steps to the step runner.
                        job = await self.job(task,controller="steps" if "beside" in task or "then" in task else "vision")
                        self.assertEqual(job["status"],"failed")
                        self.assertEqual(job["error"],"The robot did not move, because its grasp weights (grasp-v2.pt) "+words+
                                         ": run python pipeline/training/prepare_vision.py --model manipulation.")
                        self.assertFalse(job.get("commanded_control_steps"))
                        self.assertFalse(job["frames"])
            os.environ.pop("MORPHEUS_GRASP_MODEL",None)
            job = await self.job(robot="so101")
            self.assertEqual((job["status"],job["commanded_control_steps"]),("failed",0))
            self.assertIn("(grasp-so101.pt) are missing: they are not published",job["error"])
            motion.assert_not_called()

    async def test_a_person_can_answer_which_object_is_meant(self):
        """The answer repeats the same scene with the clicked point, and what was pointed at carries over to new starts."""
        question = dict(picture="data:image/png;base64,",width=640,height=480,objects=[dict(box=[1,2,30,40],point=[9,9])],guess=0)
        calls = []

        def run(task, *, skill=None, pose_seed=None, point=None, progress=None, check=None, control_counter=None, **scene):
            calls.append(dict(skill=skill,pose_seed=pose_seed,point=point,**scene))
            if skill is None and point is None:
                return dict(outcome("unsure",0,None),recognition=dict(status="unsure",question=question))
            return dict(outcome(),shown=[[1.]])

        with patch.object(V,"run",side_effect=run), patch.object(V,"load_skill",return_value=None) as load, \
                patch.object(V,"save_skill") as save:
            asked = await self.job("Move the cup to the left",station="workshop",seed=5,layout="pantry")
            self.assertEqual((asked["status"],asked["failure_code"],asked["recognition"]["question"]),("failed","unsure",question))
            url = PREFIX+"/"+asked["id"]+"/answer"
            for wrong in ({},[320,200],dict(point=[320]),dict(point=[640,10]),dict(point=[-1,10]),dict(point=["1",2]),
                          dict(point=[True,2]),dict(point=[1,2],task="Pick up the lemon")):
                self.assertEqual((await self.client.post(url,json=wrong)).status,400,wrong)
            self.assertEqual((await self.client.post(PREFIX+"/"+"0"*24+"/answer",json=dict(point=[1,2]))).status,404)
            self.assertEqual(len(calls),1)
            load.reset_mock()
            response = await self.client.post(url,json=dict(point=[320.5,200]))
            self.assertEqual(response.status,202,await response.text())
            ident = (await response.json())["id"]
            await self.jobs.task
            done = await (await self.client.get(PREFIX+"/"+ident)).json()
            load.assert_not_called()
        self.assertNotEqual(ident,asked["id"])
        self.assertEqual((done["status"],done["answers"],done["point"],done["task"]),("passed",asked["id"],[320.5,200],asked["task"]))
        again,held = calls[1],calls[2:]
        self.assertEqual(again["point"],[320.5,200])
        self.assertEqual({k:again[k] for k in ("seed","layout","station")},dict(seed=5,layout="pantry",station="workshop"))
        self.assertEqual(([c["point"] for c in held],[c["skill"]["shown"] for c in held]),([None]*3,[[[1.]]]*3))
        save.assert_called_once()
        response = await self.client.post(PREFIX+"/"+ident+"/answer",json=dict(point=[1,2]))
        self.assertEqual((response.status,(await response.json())["error"]),(400,"This run did not ask which object is meant."))

    async def runs(self, *results, task="Pick up the cup", saved=True, save=None):
        """One job in which each simulated episode takes the next result. The last one repeats."""
        used = []

        def run(asked, **_):
            used.append(results[min(len(used),len(results)-1)])
            return used[-1]

        with patch.object(V,"run",side_effect=run), patch.object(V,"save_skill",side_effect=save) as saver, \
                patch.object(V,"load_skill",return_value=dict(task=task) if saved else None):
            job = await self.job(task)
        return job,len(used),saver.call_count

    async def test_an_unsafe_run_is_never_followed_by_another_attempt_or_a_save(self):
        for name,evidence in (("contact",CONTACT),("motion",MOTION),("unverified",UNVERIFIED),("missing",None),
                              ("partial",dict(distractor_contact=False))):
            for saved in (True,False):
                for code in ("slipped","missed","no_grasp"):
                    with self.subTest(evidence=name,saved=saved,code=code):
                        job,runs,saves = await self.runs(outcome(code,evidence=evidence),outcome(),saved=saved)
                        self.assertEqual((job["status"],runs,saves),("failed",1,0))
                        if name in ("contact","motion"):
                            self.assertEqual(job["evidence"],evidence)

    def test_only_a_complete_and_clean_record_is_safe(self):
        for evidence,moved,expected in ((CLEAN,True,None),(None,False,None),(None,True,"unverified_target"),
                                        (CONTACT,True,"distractor_contact"),(MOTION,True,"distractor_motion"),
                                        (UNVERIFIED,True,"unverified_target"),({},True,"unverified_target"),
                                        (dict(CLEAN,distractor_max_motion_m=float("nan")),True,"distractor_motion")):
            self.assertEqual(V.hazard(evidence,moved),expected,evidence)

    async def test_a_refusal_before_any_motion_may_still_start_over(self):
        job,runs,saves = await self.runs(outcome("no_grasp",steps=0,evidence=None),outcome())
        self.assertEqual((job["status"],runs,saves),("passed",5,1))

    async def test_an_unsafe_held_start_ends_the_job(self):
        for evidence in (CONTACT,MOTION,UNVERIFIED,None):
            for safe_first in (0,1):
                with self.subTest(evidence=evidence,safe_first=safe_first):
                    job,runs,saves = await self.runs(outcome(),*[outcome()]*safe_first,outcome("slipped",evidence=evidence),
                                                     outcome(),saved=False)
                    self.assertEqual((job["status"],job["failure_code"]),("failed","held_starts_failed"))
                    self.assertEqual((runs,saves),(2+safe_first,0))
                    self.assertEqual(len(job["revalidation"]["cases"]),1+safe_first)
                    kept = job["revalidation"]["cases"][-1]["evidence"]
                    self.assertEqual(kept,{**kept,**(evidence or {})})

    async def test_an_ordinary_held_failure_still_measures_every_start(self):
        job,runs,saves = await self.runs(outcome(),outcome("slipped"),outcome(),saved=False)
        self.assertEqual((job["status"],runs,saves,job["revalidation"]["passed"]),("failed",4,0,2))

    async def test_an_unsafe_save_replay_keeps_its_evidence_and_writes_nothing(self):
        real,skill = V.save_skill,{**dict.fromkeys(V.SAVED),**outcome()}
        job,runs,_ = await self.runs(*[skill]*4,outcome("slipped",evidence=CONTACT),saved=False,save=real)
        self.assertEqual((job["status"],runs,job["failure_code"]),("failed",5,"slipped"))
        self.assertEqual(job["save_replay"]["evidence"],CONTACT)
        self.assertFalse((Path(self.temp.name)/V.LIBRARY_NAME).exists())

    async def test_the_real_request_path_reports_contact_and_the_policy_stop(self):
        """Everything but the models and the episode itself is real."""
        for evidence,code in ((CONTACT,"distractor_contact"),(MOTION,"distractor_motion"),(UNVERIFIED,"unverified_target")):
            with self.subTest(code=code):
                run = Mock(return_value=dict(success=False,score=-10.,frames=[],evidence=dict(evidence),telemetry=None,selected=None,
                                             stop=Stop("The object slipped.","slipped"),commanded=10))
                with patch.object(V,"run_episode",run), patch.object(V,"save_skill") as save, \
                        patch.object(V,"load_skill",return_value=dict(task="Pick up the cup")), \
                        patch.object(V,"_check_skill",return_value=([1.],{},True)), patch.object(V.grasp_model,"load"), \
                        patch.object(V,"provenance",return_value={}), \
                        patch.object(V.semantic_model,"load"), patch.object(V.semantic_owl,"load"):
                    job = await self.job()
                self.assertEqual((run.call_count,save.call_count,job["status"]),(1,0,"failed"))
                self.assertEqual((job["failure_code"],job["source"]),(code,"saved_policy"))
                self.assertEqual(job["evidence"]["distractor_contact"],evidence["distractor_contact"])
                self.assertEqual(job["evidence"]["distractor_max_motion_m"],evidence["distractor_max_motion_m"])
                self.assertEqual(job["policy_stop"],dict(code="slipped",reason="The object slipped."))
                self.assertIn("The object slipped.",job["error"])


DT = .005


def record(*legs, start=(1.1,.86,.7)):
    """Telemetry of one object. Each leg is (seconds, rise, distance to the right, left pad N, right pad N, supported)."""
    samples,at = [],np.array(start)
    here = at
    for seconds,rise,right,left_pad,right_pad,supported in legs:
        goal,ticks = at+(0,right,rise),round(seconds/DT)
        for i in range(1,ticks+1):
            x = i/ticks
            fall = x*x if not (left_pad or right_pad or supported) and goal[2]<here[2] else x
            samples.append((len(samples)+1,(here+(goal-here)*(x,x,fall))[None],(0,0,0),
                            {0:(left_pad,right_pad,supported,left_pad+right_pad>0)}))
        here = goal
    peak = max(s[1][0,2] for s in samples)-at[2]
    return dict(telemetry=SimpleNamespace(samples=samples,starts=at[None]),selected=0,stop=None,
                evidence=dict(CLEAN,lift_height_max=peak))


REST = (.5,0.,.12,0.,0.,True)


class PlacementVerdictTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real,_ = episode(place="right")

    def rejected(self, result, code="carry_unverified"):
        passed,evidence = V.placement_verdict(result,"right",DT)
        self.assertFalse(passed,evidence)
        # Everything else about the placement is fine, so only the grasp can be the reason.
        self.assertTrue(evidence["released"] and evidence["supported"],evidence)
        self.assertGreaterEqual(evidence["place_distance_m"],V.PLACE_DISTANCE)
        self.assertGreaterEqual(result["evidence"]["lift_height_max"],.08)
        self.assertLess(evidence["place_settle_m"],.003)
        self.assertEqual(V._failure(dict(result,success=False,evidence=dict(result["evidence"],**evidence)),"right"),code)
        return evidence

    def changed(self, contact):
        """The real carry with its contact record rewritten."""
        telemetry,index = self.real["telemetry"],self.real["selected"]
        samples = [(step,poses,hand,{**rows,index:contact(i,poses[index]-telemetry.starts[index],rows.get(index,(0.,0.,False,False)))})
                   for i,(step,poses,hand,rows) in enumerate(telemetry.samples)]
        return dict(self.real,telemetry=SimpleNamespace(samples=samples,starts=telemetry.starts))

    def test_a_real_carry_passes_with_margin(self):
        passed,evidence = V.placement_verdict(self.real,"right",DT)
        self.assertTrue(passed,evidence)
        self.assertGreater(evidence["carry_hold_s"],2*V.HOLD)
        self.assertGreater(evidence["carry_distance_m"],V.PLACE_DISTANCE+.01)
        self.assertLess(evidence["landing_speed_mps"],V.LANDING_SPEED/2)
        self.assertTrue(V.placement_verdict(record((1.,.12,0,5,5,False),(1.,.12,.12,5,5,False),(1.,.005,.12,5,5,False),REST),"right",DT)[0])
        # Eased down the last 3 cm by a weakening grip is still a set-down.
        self.assertTrue(V.placement_verdict(record((1.,.12,0,5,5,False),(1.,.12,.12,5,5,False),(.5,.03,.12,5,5,False),
                                                   (.6,0,.12,.5,3,False),REST),"right",DT)[0])

    def test_the_same_motion_without_both_pads_is_rejected(self):
        for name,contact in (("none",lambda i,d,row:(0.,0.,row[2],False)),("left pad",lambda i,d,row:(row[0],0.,row[2],row[3])),
                             ("right pad",lambda i,d,row:(0.,row[1],row[2],row[3])),
                             ("light touch",lambda i,d,row:(min(row[0],.9),min(row[1],.9),row[2],row[3])),
                             ("supported throughout",lambda i,d,row:(row[0],row[1],True,row[3]))):
            with self.subTest(name):
                self.rejected(self.changed(contact))

    def test_a_grasp_lost_during_the_carry_is_rejected(self):
        lost = lambda i,d,row:(0.,0.,False,False) if .05<d[1]<.07 and d[2]>.08 else row
        self.assertLess(self.rejected(self.changed(lost))["carry_distance_m"],V.PLACE_DISTANCE)

    def test_bounced_thrown_dropped_and_pushed_objects_are_rejected(self):
        for name,legs in (
                ("bounced",((.13,.09,.05,0,0,False),(.13,0,.12,0,0,False))),
                ("struck",((.05,.02,.01,9,9,False),(.13,.09,.05,0,0,False),(.13,0,.12,0,0,False))),
                ("held, then thrown",((1.,.12,0,5,5,False),(.3,.12,.04,5,5,False),(.2,0,.12,0,0,False))),
                ("carried, then dropped",((1.,.12,0,5,5,False),(1.,.12,.12,5,5,False),(.15,0,.12,0,0,False))),
                ("dropped while lowering",((1.,.12,0,5,5,False),(1.,.12,.12,5,5,False),(.5,.05,.12,5,5,False),(.1,0,.12,0,0,False))),
                ("snatched",((.1,.09,0,5,5,False),(.2,.09,.12,5,5,False),(.1,0,.12,5,5,False))),
                ("lifted, put back, then pushed",((1.,.12,0,5,5,False),(1.,0,0,5,5,False),(1.,0,.12,5,5,True)))):
            with self.subTest(name):
                self.rejected(record(*legs,REST))

    def test_an_object_moved_without_the_hand_is_rejected_in_real_physics(self):
        """The reported case: 9 cm up, 10 cm across, set down and settled while the hand stays at home."""
        class Idle:
            episode = SimpleNamespace(attempts=[],recoveries=[])

            def reset(self, target, rig):
                self.acts = 0

            def act(self, seen):
                self.acts += 1
                return Done() if self.acts>50 else Setpoint(tuple(G1.home),0.,0.,"start")

        ticks = []

        def bounce(bench, data, phase):
            ticks.append(1)
            joint = bench.model.body_jntadr[bench.props[0]]
            q,v = bench.model.jnt_qposadr[joint],bench.model.jnt_dofadr[joint]
            if len(ticks)==1:
                bounce.start = data.qpos[q:q+7].copy()
            x = min(1.,len(ticks)/100)
            if len(ticks)<=100:
                data.qpos[q:q+7] = bounce.start
                data.qpos[q+1] += .10*x
                data.qpos[q+2] += .001+.092*4*x*(1-x)
                data.qvel[v:v+6] = 0.

        result,_ = episode(policy=Idle(),disturb=bounce)
        self.assertIsNone(result["stop"])
        self.assertEqual(result["evidence"]["bilateral_contact_s"],0)
        self.rejected(result)

    def test_an_object_dropped_during_a_real_carry_is_rejected(self):
        def pull(bench, data, phase):
            data.xfrc_applied[bench.props[0]] = 0.
            if phase=="carry":
                data.xfrc_applied[bench.props[0],2] = -120.       # a firm grip withstands 60 N

        result,_ = episode(place="right",disturb=pull)
        self.assertGreater(result["evidence"]["lift_sustained_s"],V.HOLD/2)
        self.assertFalse(V.placement_verdict(result,"right",DT)[1]["carried"])


if __name__=="__main__":
    unittest.main()
