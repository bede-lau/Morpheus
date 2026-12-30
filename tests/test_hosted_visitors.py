import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

from pipeline import hosted, landmarks


class HostedVisitorIsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        original = hosted.ROOT
        shutil.copytree(original / 'rollouts' / 'kitchen', cls.root / 'rollouts' / 'kitchen')
        (cls.root / 'output' / 'simready').mkdir(parents=True)
        shutil.copy2(original / 'output' / 'simready' / 'scene.json', cls.root / 'output' / 'simready' / 'scene.json')
        cls.root_patch = patch.object(hosted, 'ROOT', cls.root)
        cls.root_patch.start()
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), hosted.HostedHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = 'http://127.0.0.1:' + str(cls.server.server_port)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
        cls.root_patch.stop()
        cls.tmp.cleanup()

    def request(self, path, token=None, body=None):
        headers = {'X-Morpheus-Visitor': token} if token else {}
        if body is not None:
            headers['Content-Type'] = 'application/json'
        req = Request(self.base + path, headers=headers, data=json.dumps(body).encode() if body is not None else None)
        try:
            with urlopen(req, timeout=10) as response:
                return response.status, json.load(response)
        except HTTPError as exc:
            return exc.code, json.load(exc)

    def test_experiment_artifacts_are_visitor_isolated(self):
        from pipeline.experiments import write
        ident = '1' * 32
        a = '2' * 64
        b = '3' * 64
        root = self.root / 'output' / 'visitors' / hashlib.sha256(a.encode()).hexdigest() / 'experiments' / ident
        write(root / 'state.json', {'id': ident, 'status': 'completed', 'total': 0})
        self.assertEqual(self.request('/api/experiments/' + ident)[0], 401)
        self.assertEqual(self.request('/api/experiments/' + ident, a)[0], 200)
        self.assertEqual(self.request('/api/experiments/' + ident, b)[0], 404)
        self.assertEqual(self.request('/api/experiments/' + ident + '/cancel', b, {})[0], 404)

    def test_experiments_refuse_start_on_serverless(self):
        from pipeline import experiments
        token = '4' * 64
        with patch.dict(os.environ, {"VERCEL": "1"}):
            status, body = self.request('/api/experiments', token, {})
        self.assertEqual(status, 503)
        self.assertIn("serverless", body["error"].lower())
        self.assertIn("persistent", body["error"].lower())

    def test_experiments_allow_read_on_serverless(self):
        from pipeline.experiments import write
        ident = '5' * 32
        token = '6' * 64
        root = self.root / 'output' / 'visitors' / hashlib.sha256(token.encode()).hexdigest() / 'experiments' / ident
        write(root / 'state.json', {'id': ident, 'status': 'completed', 'total': 0})
        with patch.dict(os.environ, {"VERCEL": "1"}):
            status, body = self.request('/api/experiments/' + ident, token)
        self.assertEqual(status, 200)
        self.assertEqual(body['status'], 'completed')

    def test_cold_start_binds_railway_port_without_contacting_asset_host(self):
        with (patch.dict(os.environ, {"PORT": "9151"}),
              patch.object(hosted, "seed_output"),
              patch.object(hosted, "prepare_collider") as fetch,
              patch.object(hosted, "ThreadingHTTPServer") as server):
            hosted.main()
        server.assert_called_once_with(("0.0.0.0", 9151), hosted.HostedHandler)
        server.return_value.serve_forever.assert_called_once()
        fetch.assert_not_called()

    def test_unavailable_collider_blocks_only_custom_plans_and_recovers(self):
        token = "1" * 64
        task = {"task": "Inspect the kitchen", "robot": "g1"}
        started, release = threading.Event(), threading.Event()

        def offline():
            started.set()
            if not release.wait(5):
                raise AssertionError("A recorded task waited on the download")
            raise OSError("Temporary network failure")

        with (patch.object(hosted, "prepare_collider", side_effect=offline) as fetch,
              patch("pipeline.task_api.plan_and_write", return_value=("inspect-the-kitchen", {})) as plan,
              ThreadPoolExecutor(max_workers=1) as pool):
            pending = pool.submit(self.request, "/api/tasks/plan", token, task)
            try:
                self.assertTrue(started.wait(3))
                self.assertEqual(self.request("/api/health")[0], 200)
                self.assertEqual(self.request("/api/tasks/plan", token, {"task": "Counter reach"})[0], 200)
            finally:
                release.set()
            self.assertEqual(pending.result()[0], 503)
            fetch.assert_called_once()
            plan.assert_not_called()
            fetch.side_effect = None
            self.assertEqual(self.request("/api/tasks/plan", token, task)[0], 200)
            plan.assert_called_once()

    def test_bad_download_never_reaches_the_planner(self):
        path = self.root / "bad-collider.glb"
        with (patch.dict(os.environ, {"MORPHEUS_COLLIDER_PATH": str(path)}),
              patch("urllib.request.urlopen", return_value=io.BytesIO(b"invalid")),
              patch("pipeline.task_api.plan_and_write") as plan):
            status, body = self.request("/api/tasks/plan", "2" * 64, {"task": "Inspect the kitchen"})
        self.assertEqual(status, 503)
        self.assertIn("collider", body["error"])
        self.assertFalse(path.exists())
        plan.assert_not_called()

    def test_existing_visitors_receive_the_current_builtin_catalog(self):
        token = 'c' * 64
        visitor = self.root / 'output' / 'visitors' / hashlib.sha256(token.encode()).hexdigest()
        shipped = self.root / 'rollouts' / 'kitchen'
        for slug in ('wipe-the-table', 'previous-custom-task'):
            folder = visitor / 'rollouts' / slug
            folder.mkdir(parents=True)
            replay = json.loads((shipped / 'wipe-the-table' / 'stretch.json').read_text())
            replay['task'] = 'Saved before deployment'
            (folder / 'stretch.json').write_text(json.dumps(replay))
        (visitor / '.ready').touch()

        status, body = self.request('/api/tasks', token)
        self.assertEqual(status, 200)
        slugs = {item['slug'] for item in body['tasks']}
        self.assertIn('drawer-opening', slugs)
        self.assertIn('previous-custom-task', slugs)
        status, current = self.request('/api/tasks/wipe-the-table/stretch', token)
        self.assertEqual(status, 200)
        self.assertEqual(current, json.loads((shipped / 'wipe-the-table' / 'stretch.json').read_text()))
        status, saved = self.request('/api/tasks/previous-custom-task/stretch', token)
        self.assertEqual(status, 200)
        self.assertEqual(saved['task'], 'Saved before deployment')

    def test_aisle_task_uses_recorded_physics_for_all_robots(self):
        token = "d" * 64
        status, body = self.request("/api/tasks/plan", token, {"task": "Aisle clearance"})
        self.assertEqual(status, 200)
        self.assertEqual(set(body["results"]), {"g1", "go2", "stretch"})
        for robot, result in body["results"].items():
            self.assertEqual(result["replay"]["physics"]["heldOutPassed"], 12)
            self.assertEqual(self.request(f"/api/tasks/aisle-clearance/{robot}", token), (200, result))
            self.assertEqual(self.request(f"/api/environments/kitchen/replays/{robot}", token), (200, result))

    def test_counter_task_serves_recorded_contact_for_all_robots(self):
        token = "e" * 64
        status, body = self.request("/api/tasks/plan", token, {"task": "Counter reach"})
        self.assertEqual(status, 200)
        self.assertEqual(set(body["results"]), {"g1", "go2", "stretch"})
        for robot, result in body["results"].items():
            replay = result["replay"]
            self.assertEqual(replay["physics"]["heldOutPassed"], 12)
            self.assertGreaterEqual(replay["physics"]["contactDwellSeconds"], .25)
            self.assertEqual(replay["frames"][-1]["contactForce"], 0)
            self.assertEqual(self.request(f"/api/tasks/counter-reach/{robot}", token), (200, result))

    def test_drawer_task_preserves_recorded_runs_for_all_robots(self):
        token = "f" * 64
        status, body = self.request("/api/tasks/plan", token, {"task": "Drawer opening"})
        self.assertEqual(status, 200)
        self.assertEqual(set(body["results"]), {"g1", "go2", "stretch"})
        for robot, result in body["results"].items():
            replay = result["replay"]
            self.assertEqual(replay["physics"]["heldOutPassed"], 12)
            self.assertGreaterEqual(replay["frames"][-1]["drawerDisplacement"], .12)
            self.assertEqual(replay["frames"][-1]["contactForce"], 0)
            self.assertEqual(self.request(f"/api/tasks/drawer-opening/{robot}", token), (200, result))

    def test_table_wipe_serves_recorded_cloth_and_scripted_previews(self):
        token = "9" * 64
        status, body = self.request("/api/tasks/plan", token, {"task": "Wipe the table"})
        self.assertEqual(status, 200)
        self.assertEqual(set(body["results"]), {"g1", "go2", "stretch"})
        result = body["results"]["stretch"]
        self.assertGreaterEqual(len(result["replay"]["cloth"]["frames"][-1]["wiped"]), 8)
        self.assertEqual(self.request("/api/tasks/wipe-the-table/stretch", token), (200, result))
        for robot in ("g1", "go2"):
            self.assertNotIn("physics", body["results"][robot]["replay"])

    def test_scene_and_plan_isolation_and_reload(self):
        a, b = 'a' * 64, 'b' * 64
        self.assertEqual(self.request('/api/objects/scene')[0], 401)
        self.assertEqual(self.request('/api/tasks', '../bad')[0], 401)
        status, original_a = self.request('/api/objects/scene', a)
        self.assertEqual(status, 200)
        self.assertEqual(original_a, self.request('/api/objects/scene', b)[1])
        changed = copy.deepcopy(original_a)
        changed['baseRevision'] = changed['revision']
        changed['replacements'] = []
        status, saved = self.request('/api/objects/scene', a, changed)
        self.assertEqual(status, 200)
        self.assertEqual(saved['replacements'], [])
        self.assertEqual(self.request('/api/objects/scene', a)[1], saved)
        self.assertEqual(self.request('/api/objects/scene', b)[1], original_a)

        seen = []
        def fake_plan(task, robots, rollouts, replays):
            seen.append(landmarks.visitor_scene_path.get())
            folder = Path(rollouts) / 'private-task'
            folder.mkdir(parents=True)
            baseline = json.loads((self.root / 'rollouts' / 'kitchen' / 'wipe-the-table' / 'stretch.json').read_text())
            (folder / 'stretch.json').write_text(json.dumps(baseline))
            Path(replays).mkdir(parents=True, exist_ok=True)
            (Path(replays) / 'stretch.json').write_text(json.dumps(baseline))
            return 'private-task', {'stretch': baseline}

        with patch.object(hosted, "prepare_collider"), patch('pipeline.task_api.plan_and_write', side_effect=fake_plan):
            self.assertEqual(self.request('/api/tasks/plan', a, {'task': 'private task', 'robot': 'stretch'})[0], 200)
        self.assertTrue(seen[0].is_file())
        self.assertIn('private-task', [t['slug'] for t in self.request('/api/tasks', a)[1]['tasks']])
        self.assertNotIn('private-task', [t['slug'] for t in self.request('/api/tasks', b)[1]['tasks']])
        self.assertEqual(self.request('/api/tasks/private-task/stretch', a)[0], 200)
        self.assertEqual(self.request('/api/tasks/private-task/stretch', b)[0], 404)
        self.assertEqual(self.request('/api/environments/kitchen/replays/stretch', a)[0], 200)


if __name__ == '__main__':
    unittest.main()
