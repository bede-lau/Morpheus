import asyncio
import json
from base64 import b64decode
from io import BytesIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from pipeline.training import discovery, kitchen_manipulation, semantic_lift, semantic_model, semantic_owl, semantic_scene
from pipeline.training.discovery_requests import EXAMPLES, parse_request
from pipeline.training.discovery_service import DiscoveryJobs, register_discovery, run_busy
from pipeline.training.vision_hooks import blackout


PREFIX = "/api/training/discovery"


class DiscoveryParserTest(unittest.TestCase):
    def test_every_example_and_novel_permuted_clauses(self):
        for room, prompts in EXAMPLES.items():
            for prompt in prompts:
                with self.subTest(prompt=prompt):
                    self.assertTrue(parse_request(room,prompt))
        a = "Push the red block to (0.95, -0.34)"
        b = "Separate the red block and the blue block by at least 0.31 m"
        self.assertEqual(parse_request("kitchen",a+" and "+b),parse_request("kitchen",b+" and "+a))
        self.assertEqual(parse_request("kitchen",b)[0]["gap"],.31)

    def test_no_ignored_clauses_and_no_blocked_or_unknown_goals(self):
        for prompt in (
            "Push the red block to (0.95, -0.34) and dance",
            "Push the red block to (0.95, -0.34) and put it somewhere",
            "Push the red block to (0.95, -0.34) past the rail",
            "Push the purple block to (0.95, -0.34)",
            "Push the red block to (1.12, -0.21)",
        ):
            with self.subTest(prompt=prompt),self.assertRaises(ValueError):
                parse_request("kitchen",prompt)


class DiscoveryRoutesTest(unittest.IsolatedAsyncioTestCase):
    async def test_unsupported_language_scope_declines_before_creating_a_job(self):
        with patch.object(semantic_model,"load",side_effect=AssertionError("Unsupported job loaded weights")):
            response = await self.client.post(PREFIX,json={
                "room":"kitchen","task":"Pick up everything except the fish",
            })
        self.assertEqual(response.status,400)
        self.assertIn("Describe one object",(await response.json())["error"])
        self.assertIsNone(self.jobs.current)

    async def asyncSetUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.storage = Path(self.temp.name)
        self.jobs = DiscoveryJobs(self.storage)
        self.old = {}

        @web.middleware
        async def errors(request,handler):
            try:
                return await handler(request)
            except ValueError as exc:
                return web.json_response({"error":str(exc)},status=400)

        app = web.Application(middlewares=[errors])
        register_discovery(app,"/api/training",self.jobs,asyncio.Lock(),lambda: run_busy(self.old,self.jobs))
        self.client = TestClient(TestServer(app))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.jobs.shutdown()
        await self.client.close()

    async def launch(self,task=EXAMPLES["kitchen"][0],*,room="kitchen"):
        return await self.client.post(PREFIX,json={"room":room,"task":task})

    async def test_every_kitchen_example_names_only_things_in_the_scene_that_the_page_opens(self):
        shown = await (await self.client.get(PREFIX+"/examples?room=kitchen")).json()
        there = {item["category"] for item in semantic_scene.scene(0)}
        for text in (*shown["language_examples"],*shown["policy_examples"],*shown["step_examples"]):
            named = {kind for kind in semantic_scene.catalogue() if kind in text.lower().replace("water bottle","" if kind=="bottle" else "water bottle")}
            self.assertTrue(named and named<=there and named<={"cup","sponge","water bottle"},(text,there))

    async def test_custom_prop_validation_and_stationary_preview(self):
        props = ["lantern","fish","truck"]
        body = dict(room="kitchen",task="Pick up the fish",props=props,seed=41)
        for invalid in (None,["fish"]*3,["fish","truck","unlisted"],["fish","truck",{}]):
            self.assertEqual((await self.client.post(PREFIX,json=dict(body,props=invalid))).status,400)
        self.assertEqual((await self.client.post(PREFIX,json=dict(body,room="studio"))).status,400)
        catalogue = await (await self.client.get(PREFIX+"/examples?room=kitchen")).json()
        self.assertEqual(catalogue["prop_catalogue"],semantic_scene.catalogue())
        request = {k:v for k,v in body.items() if k!="task"}
        with patch.object(semantic_lift.ManipulationBench,"execute",side_effect=AssertionError("Preview ran controls")):
            response = await self.client.post(PREFIX+"/preview",json=request)
            self.assertEqual(response.status,200)
            a = await response.json()
            b = await (await self.client.post(PREFIX+"/preview",json=dict(request,seed=42))).json()
        self.assertEqual(a["depth_range_mm"],[250,1250])
        self.assertEqual(len(a["depth_colors"]),5)
        for channel in ("rgb","depth"):
            prefix,data = a[channel].split(",",1)
            self.assertEqual(prefix,"data:image/png;base64")
            with Image.open(BytesIO(b64decode(data,validate=True))) as image:
                self.assertEqual((image.size,image.mode),((640,480),"RGB"))
                if channel=="depth":
                    self.assertTrue(any(r!=g or r!=b for r,g,b in image.getdata()))
            self.assertNotEqual(a[channel],b[channel])
        self.assertIsNone(self.jobs.current)

    async def test_custom_missing_target_stops_without_motion_and_policy_gets_pixels(self):
        from pipeline.training import kitchen_manipulation_physics as physics
        from pipeline.training.vision_policy import Observation

        seen = []
        original = semantic_lift.learn

        def learn(initial,*args,**kwargs):
            seen.append(initial.observation)
            return original(initial,*args,**kwargs)

        def score(crops,query):
            self.assertEqual(query,"avocado")
            self.assertTrue(all(image.ndim==3 and image.shape[-1]==3 for image in crops))
            return [0.]*len(crops)

        model = SimpleNamespace(score=score,embed=None)
        body = dict(room="kitchen",task="Pick up the avocado",props=["lantern","fish","truck"],seed=41)
        with (patch.object(semantic_model,"load",return_value=model),
              patch.object(semantic_owl,"load",return_value=model),
              patch.object(semantic_lift,"learn",side_effect=learn),
              patch.object(physics.mj,"mj_step",side_effect=AssertionError("Missing target actuated physics"))):
            response = await self.client.post(PREFIX,json=body)
            self.assertEqual(response.status,202)
            ident = (await response.json())["id"]
            await self.jobs.task
        job = await (await self.client.get(PREFIX+"/"+ident)).json()
        self.assertEqual(job["props"],body["props"])
        self.assertEqual(job["seed"],41)
        self.assertEqual(job["status"],"failed")
        self.assertEqual(job["failure_code"],"absent")
        self.assertEqual(job["commanded_control_steps"],0)
        self.assertFalse(job["frames"])
        self.assertIsNone(job["evidence"])
        self.assertEqual(len(seen),1)
        self.assertIsInstance(seen[0],Observation)
        self.assertEqual(set(vars(seen[0])),{"rgb","depth","calibration","commands","estimates"})
        self.assertEqual(len(seen[0].commands),1)
        self.assertEqual(seen[0].commands[0].origin,())
        self.assertEqual(seen[0].commands[0].jaw,0.)
        self.assertTrue(all(e.label==semantic_lift.LABEL for e in seen[0].estimates))

    async def test_local_prop_id_listing_and_invalid_assets_do_not_start_jobs(self):
        root = self.storage/"props"
        root.mkdir()
        (root/"PaperCup.glb").write_bytes(b"invalid")
        with patch.dict("os.environ",{"MORPHEUS_LOCAL_PROPS":str(root)}):
            examples = await (await self.client.get(PREFIX+"/examples?room=kitchen")).json()
            self.assertEqual(examples["prop_labels"],{"local-paper-cup":"paper cup"})
            self.assertGreater(examples["max_props"],15)
            for asset in ("local-paper-cup","../PaperCup.glb","https://example.invalid/PaperCup.glb"):
                response = await self.client.post(PREFIX,json={
                    "room":"kitchen","task":"Pick up the paper cup","props":[asset]})
                self.assertEqual(response.status,400)
                self.assertIn("GLB" if asset.startswith("local-") else "asset IDs",(await response.json())["error"])
            response = await self.client.get(PREFIX+"/props/local-paper-cup")
            self.assertEqual(response.status,404)
        self.assertIsNone(self.jobs.current)

    async def test_task_key_is_scene_independent_and_only_all_three_rechecks_save(self):
        props = ["lantern","fish","truck"]
        task = "Pick up the fish"
        library = self.storage / semantic_lift.LIBRARY_NAME
        skill = dict(task=task,seed=41,layout="tabletop",categories=props,segments=[],
                     visual_reference=[],provenance=semantic_lift.PROVENANCE,success=True,frames=[],
                     camera_backdrop=dict(status="registered_scan",registered_kitchen=True))
        with patch.object(semantic_lift,"evaluate",return_value={"success":True}):
            semantic_lift.save_skill(library,skill)
        self.assertEqual(semantic_lift.load_skill(library,"  LIFT A FISH. ")["categories"],props)
        self.assertIsNone(semantic_lift.load_skill(library,"Pick up the truck"))
        for passed,total in ((2,3),(2,2),(3,3)):
            with (patch.object(semantic_lift,"load_skill",return_value=None) as load,
                  patch.object(semantic_lift,"discover",return_value=skill) as discover,
                  patch.object(semantic_lift,"revalidate",return_value=dict(passed=passed,total=total,
                                                                           registered_kitchen_passed=passed)),
                  patch.object(semantic_lift,"save_skill") as save):
                result = dict(status="failed")
                self.jobs._semantic(dict(task=task,seed=41,layout="tabletop",props=props,progress={}),result,
                                    check=lambda:True,active_clock=lambda:0.,set_progress=lambda _:None)
            load.assert_called_once_with(library,task)
            self.assertEqual(discover.call_args.kwargs["categories"],props)
            self.assertEqual(result["revalidation"],dict(passed=passed,total=total,registered_kitchen_passed=passed))
            self.assertEqual(result["status"]=="passed",passed==total==3)
            self.assertEqual(save.called,passed==total==3)

    async def test_live_reuse_uses_current_scene_for_nominal_and_revalidation(self):
        task = "Pick up the fish"
        library = self.storage / semantic_lift.LIBRARY_NAME
        saved = dict(task=task,seed=18,layout="tabletop",categories=["helmet","fish","chair"],
                     segments=[["hold","",0.,0.,0.,0.,40]],provenance=semantic_lift.PROVENANCE,
                     visual_reference=[1.]+[0.]*(semantic_model.EMBEDDING_SIZE-1))
        library.write_text(json.dumps({'["tabletop",["helmet","fish","chair"],"fish"]':saved}))
        props = ["fish","lantern","truck"]
        seen = []

        def run(query,seed,*,layout,categories,program,reference,pose_seed=None,**kwargs):
            seen.append((seed,layout,categories,pose_seed))
            self.assertEqual(query,"fish")
            self.assertEqual(program,saved["segments"])
            self.assertEqual(reference,saved["visual_reference"])
            return program,dict(success=True,mode="frozen",frames=[],
                                camera_backdrop=dict(status="registered_scan",registered_kitchen=True)),0

        result = dict(status="failed")
        with patch.object(semantic_lift,"_run",side_effect=run):
            self.jobs._semantic(dict(task=task,seed=41,layout="pantry",props=props,progress={}),result,
                                check=lambda:True,active_clock=lambda:0.,set_progress=lambda _:None)
            self.assertEqual(seen,[(41,"pantry",props,pose) for pose in (None,907,908,909)])
            self.assertEqual(result["status"],"passed")
            self.assertEqual(result["revalidation"]["passed"],3)
            semantic_lift.evaluate(semantic_lift.load_skill(library,task))
        self.assertEqual(seen[-1],(18,"tabletop",saved["categories"],None))

    async def test_live_reuse_missing_target_never_moves_or_saves(self):
        from pipeline.training import kitchen_manipulation_physics as physics, vision_policy

        task = "Pick up the avocado"
        library = self.storage / semantic_lift.LIBRARY_NAME
        saved = dict(task=task,seed=0,layout="tabletop",categories=None,
                     segments=[["hold","",0.,0.,0.,0.,40]],provenance=semantic_lift.PROVENANCE,
                     visual_reference=[1.]+[0.]*(semantic_model.EMBEDDING_SIZE-1))
        library.write_text(json.dumps({"tabletop:avocado":saved}))
        before = library.read_bytes()
        model = SimpleNamespace(score=lambda crops,query:[0.]*len(crops),embed=None)
        body = dict(room="kitchen",task=task,props=["lantern","fish","truck"],seed=41)
        with (patch.object(semantic_model,"load",return_value=model),
              patch.object(semantic_owl,"load",return_value=model),
              patch.object(vision_policy,"resolve",side_effect=AssertionError("Missing target issued control")),
              patch.object(physics.mj,"mj_step",side_effect=AssertionError("Missing target actuated physics")),
              patch.object(semantic_lift,"save_skill") as save):
            response = await self.client.post(PREFIX,json=body)
            self.assertEqual(response.status,202)
            ident = (await response.json())["id"]
            await self.jobs.task
        job = await (await self.client.get(PREFIX+"/"+ident)).json()
        self.assertEqual(job["status"],"failed")
        self.assertEqual(job["failure_code"],"absent")
        self.assertFalse(job["frames"])
        self.assertIsNone(job["evidence"])
        self.assertEqual(library.read_bytes(),before)
        save.assert_not_called()

    async def test_language_lift_missing_local_model_does_not_fallback(self):
        with patch.dict("os.environ",{"MORPHEUS_SIGLIP_DIR":str(self.storage / "missing")}):
            response = await self.launch("Pick up the avocado")
            self.assertEqual(response.status,202)
            job = await response.json()
            await self.jobs.task
        snapshot = await (await self.client.get(PREFIX+"/"+job["id"])).json()
        self.assertEqual(snapshot["kind"],"semantic-lift")
        self.assertEqual(snapshot["status"],"failed")
        self.assertIn("SigLIP2 weights are missing",snapshot["error"])
        self.assertFalse(snapshot["frames"])

    async def test_language_layout_is_validated_and_archived(self):
        base = dict(room="kitchen",task="Pick up the toy car")
        for req in (dict(base,layout="unknown"),dict(base,task=EXAMPLES["kitchen"][0],layout="pantry")):
            self.assertEqual((await self.client.post(PREFIX,json=req)).status,400)
        with patch.dict("os.environ",{"MORPHEUS_SIGLIP_DIR":str(self.storage / "missing")}):
            response = await self.client.post(PREFIX,json=dict(base,layout="pantry"))
            self.assertEqual(response.status,202)
            ident = (await response.json())["id"]
            await self.jobs.task
        snapshot = await (await self.client.get(PREFIX+"/"+ident)).json()
        self.assertEqual(snapshot["layout"],"pantry")
        self.assertEqual(snapshot["kind"],"semantic-lift")

    async def test_http_validation_and_shared_running_gate(self):
        state = await self.client.post(PREFIX,json={"room":"kitchen","task":EXAMPLES["kitchen"][0],
                                                    "observation":"state"})
        self.assertEqual(state.status,400)
        res = await self.launch(EXAMPLES["kitchen"][0]+" and draw a picture")
        self.assertEqual(res.status,400)
        self.assertIn("error",await res.json())
        self.old["training"] = SimpleNamespace(active=True)
        self.assertEqual((await self.launch()).status,400)
        self.old["training"].active = False
        info = await self.client.get(PREFIX+"/examples?room=studio")
        self.assertEqual((await info.json())["examples"],list(EXAMPLES["studio"]))
        self.assertEqual((await self.client.get(PREFIX+"/unknown")).status,404)

    async def test_cancel_active_job_and_reload_archived_snapshot(self):
        touched = threading.Event()

        def fake(room,goals,*,check,progress,clock,observation):
            self.assertEqual(observation,"camera")
            progress(dict(stage="search",trial=1,budget=192,best=-.4))
            touched.set()
            for _ in range(100):
                if not check():
                    return {"status":"failed","frames":[],"reason":"cancelled"}
                threading.Event().wait(.005)
            raise AssertionError("cancel did not reach the worker")

        with patch.object(discovery,"discover",fake):
            response = await self.launch()
            self.assertEqual(response.status,202)
            run = await response.json()
            self.assertEqual(run["status"],"refine")
            self.assertTrue(await asyncio.to_thread(touched.wait,1))
            self.assertTrue(run_busy(self.old,self.jobs))
            self.assertEqual((await self.launch()).status,400)
            path = PREFIX+"/"+run["id"]
            res = await self.client.get(path)
            self.assertEqual((await res.json())["progress"]["trial"],1)
            cancelled = await self.client.post(path+"/cancel",json={})
            self.assertEqual(cancelled.status,202)
            await self.jobs.task
        self.assertFalse(run_busy(self.old,self.jobs))
        final = await (await self.client.get(path)).json()
        self.assertEqual(final["status"],"failed")
        self.assertIn("cancelled",final["error"].lower())
        self.assertEqual(DiscoveryJobs(self.storage).read(run["id"]),final)

    async def test_real_kitchen_job_verifies_and_reuses_persisted_skill(self):
        room, task = "kitchen", EXAMPLES["kitchen"][0]
        for expected_stage in ("search","reuse"):
            started = monotonic()
            res = await self.launch()
            self.assertEqual(res.status,202)
            ident = (await res.json())["id"]
            await self.jobs.task
            final = await (await self.client.get(PREFIX+"/"+ident)).json()
            self.assertEqual(final["status"],"passed",final.get("error"))
            held = final["revalidation"]
            self.assertEqual((held["passed"],held["total"],held["as_is"]+held["replanned"]),(3,3,3))
            self.assertEqual(final["frames"][1]["time"],.05)
            self.assertEqual(final["progress"]["source"],expected_stage)
            self.assertIsNotNone(discovery.load_skill(self.storage/"camera-skills.json",room,parse_request(room,task),
                                                      observation="camera"))
            self.assertEqual(final["observation"]["mode"],"camera")
            self.assertGreater(final["camera"]["stored"],0)
            camera_url = f"{PREFIX}/{ident}/camera/0?channel=depth"
            camera = await self.client.get(camera_url)
            png = await camera.read()
            self.assertEqual(camera.content_type,"image/png")
            self.assertEqual(png[24],16)
            self.assertEqual(DiscoveryJobs(self.storage).read_camera(ident,0,"depth"),png)
            self.assertLessEqual((self.storage/(ident+".camera.zip")).stat().st_size,3_000_000)
            print(f"HTTP {room} {expected_stage}: {task} — 3/3 unseen ({held['as_is']} as-is, "
                  f"{held['replanned']} replanned); {monotonic()-started:.2f}s",flush=True)

    async def test_manipulation_http_seeded_lift_open_and_reuse(self):
        examples = await (await self.client.get(PREFIX+"/examples?room=kitchen")).json()
        self.assertEqual(examples["examples"],[*kitchen_manipulation.EXAMPLES,*EXAMPLES["kitchen"]])
        self.assertEqual(examples["experimental_examples"],[kitchen_manipulation.TASKS[2]])
        lift = "Pick up unfamiliar object 314"
        for options in ({"seed":-1},{"variation":None},{"variation":{"hinge":{"side":"north"}}},
                        {"room":"studio"}):
            response = await self.client.post(PREFIX,json=dict({"room":"kitchen","task":lift},**options))
            self.assertEqual(response.status,400)
        for task,expected_source in (("Open the cupboard to 55 degrees","search"),(lift,"search"),(lift,"reuse")):
            response = await self.client.post(PREFIX,json={"room":"kitchen","task":task,"seed":2,
                                                          "variation":{"hinge":{"side":"right"}}})
            self.assertEqual(response.status,202,await response.text())
            ident = (await response.json())["id"]
            await self.jobs.task
            job = await (await self.client.get(PREFIX+"/"+ident)).json()
            self.assertEqual(job["kind"],"manipulation")
            self.assertEqual(job["status"],"passed",job.get("error"))
            self.assertEqual(job["progress"]["source"],expected_source)
            self.assertEqual(job["revalidation"]["passed"],3)
            self.assertEqual(len(job["revalidation"]["cases"]),3)
            self.assertEqual(job["frames"][1]["time"],.05)
            if task==lift:
                self.assertGreater(job["evidence"]["lift_height_max"],.08)
                self.assertEqual(job["frames"][-1]["objects"][0]["name"],"unfamiliar")
            else:
                self.assertGreaterEqual(job["evidence"]["door_angle_final_deg"],55)
                self.assertEqual(job["frames"][0]["door"]["angle"],0.)
            self.assertIsNotNone(kitchen_manipulation.load_skill(
                self.storage/("camera-"+kitchen_manipulation.LIBRARY_NAME),task,observation="camera"))

    def test_manipulation_budget_includes_three_rechecks_and_stays_bounded(self):
        clock = SimpleNamespace(now=0.)
        clock.monotonic = lambda: clock.now
        observed = []

        def timed(run, result, *, check, **kwargs):
            for seconds in (30., 42., 119., 120.):
                clock.now = seconds
                observed.append(check())
            result.update(status="passed", error=None)

        run = dict(kind="manipulation", room="kitchen", progress={}, perception={"blind": False})
        with patch("pipeline.training.discovery_service.time", clock), \
             patch.object(self.jobs, "_manipulation", timed), patch.object(self.jobs, "_archive"):
            self.jobs._execute(run)
        self.assertEqual(observed, [True, True, True, False])
        self.assertEqual(run["status"], "failed")
        self.assertIn("time limit", run["error"])

    async def test_combined_manipulation_returns_evidence_from_the_same_rollout(self):
        response = await self.launch(kitchen_manipulation.TASKS[2])
        self.assertEqual(response.status,202)
        ident = (await response.json())["id"]
        await self.jobs.task
        job = await (await self.client.get(PREFIX+"/"+ident)).json()
        self.assertEqual(job["status"],"passed",job.get("error"))
        self.assertEqual([goal["type"] for goal in job["goals"]],["open","lift"])
        self.assertEqual(job["frames"][0]["door"]["angle"],0.)
        self.assertGreater(job["frames"][-1]["door"]["angle"],0.)
        self.assertGreaterEqual(job["evidence"]["lift_sustained_s"],.5)
        self.assertEqual(job["revalidation"]["passed"],3)
        last = job["frames"][-1]
        self.assertEqual(last["progress"],1.)
        self.assertAlmostEqual(math.degrees(last["door"]["angle"]),job["evidence"]["door_angle_final_deg"])
        self.assertEqual(last["objects"][0]["pos"],job["evidence"]["object_final_pos"])

    async def test_legacy_blind_recording_is_published_without_qualification(self):
        discover = kitchen_manipulation.discover
        task = "Pick up unfamiliar object 96516"
        with patch.object(kitchen_manipulation,"discover",side_effect=lambda *a,**kw:
                          discover(*a,**kw,frame_hook=blackout())):
            response = await self.launch(task)
            self.assertEqual(response.status,202)
            ident = (await response.json())["id"]
            await self.jobs.task
        job = await (await self.client.get(PREFIX+"/"+ident)).json()
        self.assertEqual((job["status"],job["failure_code"]),("failed","blind"))
        self.assertEqual(job["steps"],60)
        self.assertEqual(job["revalidation"]["passed"],0)
        self.assertTrue(job["evidence"]["partial"])
        self.assertEqual([f["time"] for f in job["frames"]],[0.,.05,.10,.15,.20,.25,.30])
        self.assertEqual(job["frames"][-1]["objects"][0]["pos"],job["evidence"]["object_final_pos"])

    async def test_real_conjunction_studio_and_directional_relation(self):
        cases = (
            ("kitchen","Push the red block to (0.90, -0.33) and separate the red block and the blue block by at least 0.27 m",
             {"at","separate"}),
            ("studio",EXAMPLES["studio"][0],{"in_region","left_of"}),
            ("kitchen","Put the red block 0.27 m left of the blue block",{"left_of"}),
            ("kitchen","Push the red block to (0.89, -0.34) and separate the red block and the blue block by at least 0.275 m",
             {"at","separate"}),
            ("workshop",EXAMPLES["workshop"][0],{"in_region","avoid"}),
        )
        for room,task,kinds in cases:
            with self.subTest(task=task):
                started = monotonic()
                goals = parse_request(room,task)
                self.assertIsNone(discovery.load_skill(self.storage/"camera-skills.json",room,goals,observation="camera"))
                response = await self.launch(task,room=room)
                self.assertEqual(response.status,202)
                ident = (await response.json())["id"]
                await self.jobs.task
                run = await (await self.client.get(PREFIX+"/"+ident)).json()
                self.assertEqual(run["status"],"passed",run)
                self.assertEqual(run["progress"]["source"],"search")
                held = run["revalidation"]
                self.assertEqual((held["passed"],held["total"],held["as_is"]+held["replanned"]),(3,3,3))
                self.assertGreater(run["progress"]["segments"],0)
                self.assertEqual({goal["kind"] for goal in run["goals"]},kinds)
                self.assertEqual(run["frames"][-1]["phase"],"settle")
                self.assertIsNotNone(discovery.load_skill(self.storage/"camera-skills.json",room,goals,observation="camera"))
                print(f"HTTP {room}: {task} — 3/3 unseen ({held['as_is']} as-is, {held['replanned']} replanned); "
                      f"{monotonic()-started:.2f}s",flush=True)

    def test_cold_directional_pushes_solve_in_few_trials(self):
        cases = (
            ("kitchen","Put the red block 0.27 m left of the blue block"),
            ("kitchen","Put the red block 0.2701 m left of the blue block"),
            ("studio","Put the box right of the cylinder by 0.25 m"),
        )
        for room,task in cases:
            with self.subTest(task=task):
                skill = discovery.discover(room,parse_request(room,task),budget=6)
                self.assertEqual(skill["status"],"passed",skill["reason"])
                self.assertLessEqual(skill["trials"],6)

    async def test_pause_resume_preserves_worker_trial_and_active_clock(self):
        first = threading.Event()
        release = threading.Event()
        second = threading.Event()
        cancel = threading.Event()
        active_times = []
        def fake(room,goals,*,check,progress,clock,observation):
            self.assertEqual(observation,"camera")
            progress(dict(stage="search",trial=1,budget=192,best=0))
            active_times.append(clock())
            first.set()
            if not release.wait(3) or not check():
                raise AssertionError("worker did not resume")
            active_times.append(clock())
            progress(dict(stage="search",trial=2,budget=192,best=1))
            second.set()
            cancel.wait(3)
            check()
            return {"status":"failed","frames":[],"reason":"cancelled"}

        with patch.object(discovery,"discover",side_effect=fake) as worker:
            run = await (await self.launch()).json()
            path = PREFIX+"/"+run["id"]
            try:
                self.assertTrue(await asyncio.to_thread(first.wait,2))
                paused = await self.client.post(path+"/pause")
                self.assertEqual(paused.status,202)
                release.set()
                self.assertFalse(await asyncio.to_thread(second.wait,.25))
                state = await (await self.client.get(path)).json()
                self.assertTrue(state["paused"])
                self.assertEqual(state["progress"]["trial"],1)
                self.assertTrue(run_busy(self.old,self.jobs))
                self.assertEqual((await self.client.post(path+"/resume")).status,202)
                self.assertTrue(await asyncio.to_thread(second.wait,2))
                state = await (await self.client.get(path)).json()
                self.assertFalse(state["paused"])
                self.assertEqual(state["progress"]["trial"],2)
                self.assertEqual(worker.call_count,1)
                self.assertLess(active_times[1]-active_times[0],.25)
            finally:
                release.set()
                cancel.set()
                self.jobs.stop(run["id"])
                await self.jobs.task


if __name__=="__main__":
    unittest.main()
