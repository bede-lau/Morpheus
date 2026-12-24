"""Discover Skills with the vision policy: routing, progress, held starts and saved skills."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from pipeline.training import semantic_lift, vision_manipulation as V
from pipeline.training.discovery_service import DiscoveryJobs, register_discovery, run_busy
from pipeline.training.grasp_model import ModelMissing

PREFIX = "/api/training/discovery"


def outcome(code=None, steps=10):
    return dict(task="Pick up the cup",success=code is None,failure_code=code,reason=code,frames=[],evidence=None,mode="policy",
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
        response = await self.client.post(PREFIX,json=dict(room="kitchen",task=task,controller="vision",**options))
        self.assertEqual(response.status,202,await response.text())
        ident = (await response.json())["id"]
        await self.jobs.task
        return await (await self.client.get(PREFIX+"/"+ident)).json()

    async def test_requests_are_validated_before_a_job_starts(self):
        base = dict(room="kitchen",task="Pick up the cup")
        for request in (dict(base,controller="magic"),dict(base,station="workshop"),
                        dict(base,controller="vision",station="moon"),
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

    async def test_a_saved_skill_runs_first_and_only_a_failed_grasp_starts_over(self):
        for code,runs,source in ((None,1,"saved_policy"),("slipped",2,"vision_policy"),("absent",1,"saved_policy"),
                                 ("blind",1,"saved_policy"),("distractor_contact",1,"saved_policy")):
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
                self.assertEqual(job["status"],"passed" if code in (None,"slipped") else "failed")
                self.assertEqual(save.call_count,int(code=="slipped"))

    async def test_missing_weights_fail_plainly_without_falling_back(self):
        with patch.object(V,"load_skill",return_value=None), patch.object(semantic_lift,"nominal_lift") as search, \
                patch.object(V.grasp_model,"load",side_effect=ModelMissing("Grasp weights are missing.")):
            job = await self.job()
        self.assertEqual((job["status"],job["error"]),("failed","Grasp weights are missing."))
        self.assertEqual(job["commanded_control_steps"],0)
        search.assert_not_called()


if __name__=="__main__":
    unittest.main()
