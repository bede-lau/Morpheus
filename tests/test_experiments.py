"""Behavioral tests for independent, seeded geometric experiment campaigns."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline import experiments as e


class ScenarioTests(unittest.TestCase):
    def config(self):
        asset = {"id": "bowl", "category": "bowl", "dimensions": [0.1, 0.1, 0.1]}
        return {
            "seed": 42,
            "tasks": ["bowl"],
            "assets": [asset],
            "distractors": 0,
            "edgeMargin": 0.02,
            "gap": 0.01,
            "surfaces": [
                {"id": "table", "kind": "table", "height": 0.7, "bounds": [0, 0, 1, 1]}
            ],
        }

    def test_seed_and_identity(self):
        c = self.config()
        a = e.sample(c, 7)
        self.assertEqual(a, e.sample(c, 7))
        self.assertNotEqual(a, e.sample(c, 8))
        self.assertEqual(a["objects"][0]["id"], "generated.target-bowl")
        self.assertEqual(a["objects"][0]["role"], "target-bowl")
        self.assertEqual(c, self.config())

    def test_impossible_support_exhausts(self):
        c = self.config()
        c["surfaces"][0]["bounds"] = [0, 0, 0.02, 0.02]
        s = e.sample(c, 0)
        self.assertEqual(s["status"], "generation_exhausted")
        self.assertEqual(s["rejections"], 200)

    def test_objects_stay_supported_and_separated(self):
        c = self.config()
        c["distractors"] = 3
        for i in range(30):
            s = e.sample(c, i)
            self.assertEqual(s["status"], "valid")
            for o in s["objects"]:
                x0, y0, x1, y1 = o["bounds"]
                self.assertGreaterEqual(x0, 0.02)
                self.assertLessEqual(x1, 0.98)
                self.assertGreaterEqual(y0, 0.02)
                self.assertLessEqual(y1, 0.98)

    def test_error_excluded_from_denominator(self):
        rows = [
            {
                "task": "bowl",
                "robot": "stretch",
                "status": s,
                "duration": 1,
                "pathLength": 2,
                "minimumBaseClearance": 0.1,
            }
            for s in ["completed", "failed", "partial", "error"]
        ]
        s = e.summary(rows)["bowl/stretch"]
        self.assertEqual(s["evaluated"], 3)
        self.assertEqual(s["errors"], 1)
        self.assertAlmostEqual(s["completionRate"], 1 / 3)
        self.assertLess(s["wilson95"][0], 1 / 3)
        self.assertGreater(s["wilson95"][1], 1 / 3)

    def test_reject_traversal(self):
        with self.assertRaises(ValueError):
            e.Store().path("../secret")

    def test_changed_object_scene_rejected(self):
        with patch.object(
            e,
            "defaults",
            return_value={"environmentRevision": "same", "source": {"revision": 2}},
        ):
            with self.assertRaisesRegex(ValueError, "object scene changed"):
                e.freeze({"environmentRevision": "same", "source": {"revision": 1}})

    def test_browser_scene_round_trip_preserves_revision_check(self):
        scene = {"revision": 2, "replacements": [{"quaternion": [1.0, -0.0, 0.0, 0.0]}]}
        base = {**self.config(), "environmentRevision": "abc", "source": scene,
                "repetitions": 1, "robots": ["stretch"]}
        with patch.object(e, "defaults", return_value=base):
            for rotation, expected in (
                ([1, 0, 0, 0], "review"),  # unchanged, proceeds to surface review
                ([0.999, 0, 0, 0], "object scene changed"),
                ([True, 0, 0, 0], "object scene changed"),
            ):
                source = {"revision": 2, "replacements": [{"quaternion": rotation}]}
                with self.subTest(rotation=rotation), self.assertRaisesRegex(ValueError, expected):
                    e.freeze({"environmentRevision": "abc", "source": source})

    def test_unreviewed_surfaces_rejected(self):
        with (
            patch.object(
                e,
                "defaults",
                return_value={
                    "environmentRevision": "abc",
                    **self.config(),
                    "repetitions": 1,
                    "robots": ["stretch"],
                    "source": {},
                    "assets": [{"id": "bowl", "category": "bowl"}],
                },
            ),
            self.assertRaisesRegex(ValueError, "review"),
        ):
            e.freeze({"environmentRevision": "abc", **self.config()})

    def test_persistence_resume_does_not_repeat_completed_trials(self):
        c = self.config()
        c.update(repetitions=2, robots=["stretch"])
        with tempfile.TemporaryDirectory() as d:
            store = e.Store(d)
            ident = "a" * 32

            def evaluate(c, s, t, r):
                return {
                    "scenario": s["index"],
                    "task": t,
                    "robot": r,
                    "status": "error",
                }

            with patch.object(e, "evaluate", side_effect=evaluate) as run:
                e.LOCK.acquire()
                store.run(ident, c)
                self.assertEqual(run.call_count, 2)
                e.LOCK.acquire()
                store.run(ident, c)
                self.assertEqual(run.call_count, 2)
            self.assertEqual(len(store.get(ident)["results"]), 2)

    def test_orphan_running_job_is_resumable(self):
        with tempfile.TemporaryDirectory() as d:
            store = e.Store(d)
            ident = "b" * 32
            e.write(
                store.path(ident) / "state.json",
                {"status": "running", "id": ident, "total": 1},
            )
            self.assertEqual(store.get(ident)["status"], "interrupted")

    def test_mesh_support_rejects_void_and_height_mismatch(self):
        c = self.config()
        c["supportGrid"] = {
            "xs": [0, 0.5, 1],
            "ys": [0, 0.5, 1],
            "height": [[0.7] * 3] * 3,
            "occupied": [[True] * 3] * 3,
        }
        self.assertTrue(e.supported(c, [0.2, 0.2, 0.8, 0.8], 0.7))
        self.assertFalse(e.supported(c, [0.2, 0.2, 0.8, 0.8], 1.0))
        c["supportGrid"]["occupied"][1][1] = False
        self.assertFalse(e.supported(c, [0.2, 0.2, 0.8, 0.8], 0.7))

    def test_landing_checks_actual_point_reach(self):
        from types import SimpleNamespace

        import numpy as np

        from pipeline.task_planner import simulate

        lm = {
            "id": "destination",
            "kind": "table",
            "label": "table",
            "position": [2, 0, 0.35],
            "size": [4, 1, 0.7],
            "experimentDestination": True,
        }
        world = SimpleNamespace(
            spawn=np.array([-0.4, 0]), spawn_yaw=0, mesh=None, by_id={"destination": lm}, info={}
        )
        # Regression: a base near a broad region's edge is not near its center.
        world.landmark_rect = lambda lm: (0, -0.5, 4, 0.5)
        world.approach = lambda *args, **kw: {
            "position": np.array([-0.4, 0]),
            "distance": 0.4,
            "yaw": 0,
        }
        world.astar = lambda *args: [np.array([-0.4, 0])]
        world.smooth = lambda robot, path: path
        _timeline, results, status = simulate(
            world,
            "stretch",
            "Experiment transfer bowl",
            [
                {"action": "navigate", "target": "destination"},
                {"action": "place", "target": "destination"},
            ],
        )
        self.assertNotEqual(status, "completed")
        self.assertIn("reach", results[-1]["note"])

    def test_carried_proxy_detects_obstacle(self):
        c = self.config()
        c["room"] = {"objects": [{"position": [0.5, 0, 0.95], "size": [0.1, 0.2, 0.2]}]}
        obj = {"id": "target-bowl", "asset": {"dimensions": [0.1, 0.1, 0.1]}}
        scenario = {"objects": [obj]}
        carry = {
            "objectId": "target-bowl",
            "pickTime": 0,
            "placeTime": 2,
            "pickAt": [0.415, 0, 0.95],
            "placeAt": [1, 0, 0.95],
            "carryOffset": [0, 0, 0.05],
        }
        replay = {
            "robot": "stretch",
            "carried": [carry],
            "frames": [
                {"time": 0, "position": [0, 0.02, 0], "yaw": 0, "armExtension": 0},
                {"time": 1, "position": [0.1, 0.02, 0], "yaw": 0, "armExtension": 0},
            ],
        }
        self.assertIsNotNone(e.carried_collision(c, scenario, replay))
        c["room"]["objects"] = []
        self.assertIsNone(e.carried_collision(c, scenario, replay))
        scenario["objects"].append(
            {
                "id": "rotated-spoon",
                "position": [0.41516, 0.12, 0.95],
                "asset": {"dimensions": [0.4, 0.02, 0.02]},
                "bounds": [0.40516, -0.08, 0.42516, 0.32],
            }
        )
        self.assertIsNotNone(e.carried_collision(c, scenario, replay))

    def test_real_planner_uses_scenario_target(self):
        if not Path("public/samples/rustic-kitchen-collider.glb").exists():
            self.skipTest("sample collider absent")
        c = e.defaults()
        for s in c["surfaces"]:
            s["reviewed"] = True
        c = e.freeze(c)
        scenario = e.sample(c, 0)
        self.assertEqual(scenario["status"], "valid")
        r = e.evaluate(c, scenario, "bowl", "stretch")
        target = next(
            l for l in r["envelope"]["replay"]["landmarks"] if l["id"] == "target-bowl"
        )
        self.assertEqual(
            target["position"],
            next(o for o in scenario["objects"] if o["role"] == "target-bowl")[
                "position"
            ],
        )
        self.assertNotIn("physics", r["envelope"]["replay"])

    def test_implementation_identity_no_scipy_dependency(self):
        """Regression: implementation_identity() must not require scipy (removed in #19)."""
        identity = e.implementation_identity()
        self.assertIn("code", identity)
        self.assertIn("packages", identity)
        self.assertNotIn("scipy", identity["packages"])
        self.assertIn("numpy", identity["packages"])
        self.assertIn("trimesh", identity["packages"])
        self.assertIn("mujoco", identity["packages"])
        self.assertEqual(len(identity["code"]), 64)

    def test_implementation_identity_includes_raster_module(self):
        """The implementation hash must include raster.py which replaced scipy.ndimage."""
        from pathlib import Path
        import hashlib

        root = Path(e.__file__).parent
        raster_path = root / "raster.py"
        self.assertTrue(raster_path.exists(), "raster.py must exist in pipeline/")
        raster_content = raster_path.read_bytes()
        identity = e.implementation_identity()
        files = (
            "experiments.py",
            "task_planner.py",
            "landmarks.py",
            "room_mesh.py",
            "raster.py",
            "calibrated_room.py",
        )
        for name in files:
            self.assertTrue((root / name).exists(), f"{name} must exist in pipeline/")
        all_content = b"".join((root / name).read_bytes() for name in files)
        expected_hash = hashlib.sha256(all_content).hexdigest()
        self.assertEqual(identity["code"], expected_hash)
        # Rotation helper is hashed so changing it invalidates resume identity.
        without_calibration = hashlib.sha256(
            b"".join((root / name).read_bytes() for name in files if name != "calibrated_room.py")
        ).hexdigest()
        self.assertNotEqual(identity["code"], without_calibration)

    def test_carried_proxy_uses_rotated_room_box_extents(self):
        """A 90° Z-rotated thin box must collide at its long-axis tip, matching the pre-rotated size."""
        import math

        c = self.config()
        obj = {"id": "target-bowl", "asset": {"dimensions": [0.1, 0.1, 0.1]}}
        scenario = {"objects": [obj]}
        # Analytic Stretch tip at t=0 is ~(0.415, 0, lift); place the box so that tip
        # sits at the long-axis tip (center offset by 0.4 m along -Y).
        center = [0.41516, -0.4, 0.95]
        rotated = {
            "position": center,
            "size": [0.8, 0.04, 0.4],
            "quaternion": [
                math.cos(math.pi / 4),
                0,
                0,
                math.sin(math.pi / 4),
            ],
            "enabled": True,
        }
        prerotated = {
            "position": center,
            "size": [0.04, 0.8, 0.4],
            "quaternion": [1, 0, 0, 0],
            "enabled": True,
        }
        unrotated = {**rotated, "quaternion": [1, 0, 0, 0]}
        carry = {
            "objectId": "target-bowl",
            "pickTime": 0,
            "placeTime": 2,
            "pickAt": [0.415, 0, 0.95],
            "placeAt": [1, 0, 0.95],
            "carryOffset": [0, 0, 0.05],
        }
        replay = {
            "robot": "stretch",
            "carried": [carry],
            "frames": [
                {"time": 0, "position": [0, 0.02, 0], "yaw": 0, "armExtension": 0},
                {"time": 1, "position": [0.1, 0.02, 0], "yaw": 0, "armExtension": 0},
            ],
        }
        hx, hy, hz = e._box_half_extents(rotated)
        self.assertAlmostEqual(hx, 0.02, places=5)
        self.assertAlmostEqual(hy, 0.4, places=5)
        self.assertAlmostEqual(hz, 0.2, places=5)
        c["room"] = {"objects": [prerotated]}
        self.assertEqual(e.carried_collision(c, scenario, replay), 0.0)
        c["room"] = {"objects": [rotated]}
        self.assertEqual(e.carried_collision(c, scenario, replay), 0.0)
        c["room"] = {"objects": [unrotated]}
        self.assertIsNone(e.carried_collision(c, scenario, replay))

    def test_carried_proxy_includes_release_point(self):
        """The sweep must cover the final placeAt sample, not stop at the prior 10 Hz frame."""
        c = self.config()
        obj = {"id": "target-bowl", "asset": {"dimensions": [0.1, 0.1, 0.1]}}
        scenario = {"objects": [obj]}
        # Thin shelf at the release height: frames before placeTime stay above it.
        c["room"] = {
            "objects": [
                {
                    "position": [1.0, 0.0, 0.70],
                    "size": [0.3, 0.3, 0.02],
                    "enabled": True,
                }
            ]
        }
        carry = {
            "objectId": "target-bowl",
            "pickTime": 0,
            "placeTime": 1.0,
            "pickAt": [0.415, 0, 0.95],
            "placeAt": [1.0, 0.0, 0.70],
            "carryOffset": [0, 0, 0.05],
        }
        replay = {
            "robot": "stretch",
            "carried": [carry],
            "frames": [
                {"time": 0.0, "position": [0, 0.02, 0], "yaw": 0, "armExtension": 0},
                {"time": 0.9, "position": [0.5, 0.02, 0], "yaw": 0, "armExtension": 0},
            ],
        }
        self.assertIsNotNone(e.carried_collision(c, scenario, replay))

    def test_carried_proxy_release_ignores_carry_offset_height(self):
        """placeAt is already the object centre; adding carryOffset would false-hit overhead boxes."""
        c = self.config()
        obj = {"id": "target-bowl", "asset": {"dimensions": [0.1, 0.1, 0.1]}}
        scenario = {"objects": [obj]}
        # 2 cm overhead box centred at z=1.10; a 10 cm object released at z=1.00 clears it.
        c["room"] = {
            "objects": [
                {
                    "position": [0.41516, 0.0, 1.10],
                    "size": [0.3, 0.3, 0.02],
                    "enabled": True,
                }
            ]
        }
        carry = {
            "objectId": "target-bowl",
            "pickTime": 0,
            "placeTime": 1.0,
            "pickAt": [0.415, 0, 1.00],
            "placeAt": [0.41516, 0.0, 1.00],
            "carryOffset": [0, 0, 0.05],
        }
        replay = {
            "robot": "stretch",
            "carried": [carry],
            "frames": [
                {"time": 0.0, "position": [0, 0.02, 0], "yaw": 0, "armExtension": 0},
                {"time": 0.9, "position": [0, 0.02, 0], "yaw": 0, "armExtension": 0},
            ],
        }
        self.assertIsNone(e.carried_collision(c, scenario, replay))

    def test_unselected_saved_objects_do_not_reuse_task_roles(self):
        """A saved ID of target-bowl must not collide with the selected task role."""
        c = self.config()
        c["surfaces"] = [
            {"id": "table", "kind": "table", "height": 0.7, "bounds": [0, 0, 2, 2]}
        ]
        c["source"] = {
            "revision": "src",
            "replacements": [
                {
                    "id": "target-bowl",
                    "assetId": "bowl",
                    "asset": {"category": "bowl", "dimensions": [0.1, 0.1, 0.1]},
                    "scale": 1,
                },
                {
                    "id": "other-bowl",
                    "assetId": "bowl",
                    "asset": {"category": "bowl", "dimensions": [0.1, 0.1, 0.1]},
                    "scale": 1,
                },
            ],
        }
        c["targetIds"] = {"bowl": "other-bowl"}
        scenario = e.sample(c, 0)
        self.assertEqual(scenario["status"], "valid")
        by_id = {o["id"]: o["role"] for o in scenario["objects"]}
        self.assertEqual(by_id["other-bowl"], "target-bowl")
        self.assertEqual(by_id["target-bowl"], "saved-target-bowl")
        self.assertEqual(
            len([o for o in scenario["objects"] if o["role"] == "target-bowl"]), 1
        )
        self.assertEqual(len({o["id"] for o in scenario["objects"]}), len(scenario["objects"]))

    def test_generated_ids_stay_distinct_from_saved_ids(self):
        """Synthetic targets/distractors must not reuse saved IDs like target-bowl or distractor-0."""
        c = self.config()
        c["distractors"] = 3
        c["surfaces"] = [
            {"id": "table", "kind": "table", "height": 0.7, "bounds": [0, 0, 3, 3]}
        ]
        c["source"] = {
            "revision": "src",
            "replacements": [
                {
                    "id": "target-bowl",
                    "assetId": "bowl",
                    "asset": {"category": "bowl", "dimensions": [0.1, 0.1, 0.1]},
                    "scale": 2,
                },
                {
                    "id": "distractor-0",
                    "assetId": "bowl",
                    "asset": {"category": "bowl", "dimensions": [0.1, 0.1, 0.1]},
                    "scale": 3,
                },
            ],
        }
        c["targetIds"] = {"bowl": None}
        scenario = None
        for index in range(40):
            candidate = e.sample(c, index)
            if candidate["status"] != "valid":
                continue
            if any(o["role"].startswith("distractor-") for o in candidate["objects"]):
                scenario = candidate
                break
        self.assertIsNotNone(scenario, "expected a sample that emits generated distractors")
        ids = [o["id"] for o in scenario["objects"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("target-bowl", ids)
        self.assertIn("distractor-0", ids)
        self.assertIn("generated.target-bowl", ids)
        target = next(o for o in scenario["objects"] if o["role"] == "target-bowl")
        self.assertEqual(target["id"], "generated.target-bowl")
        self.assertEqual(target["scale"], 1)
        saved_distractor = next(o for o in scenario["objects"] if o["id"] == "distractor-0")
        self.assertEqual(saved_distractor["role"], "saved-distractor-0")
        self.assertEqual(saved_distractor["scale"], 3)
        generated = [o for o in scenario["objects"] if o["role"].startswith("distractor-")]
        self.assertTrue(generated)
        for o in generated:
            self.assertTrue(o["id"].startswith("generated."))
            self.assertEqual(o["scale"], 1)

    def test_carried_proxy_release_uses_place_at_not_tip(self):
        """When tip XY overshoots placeAt, the sweep must still hit an obstacle at placeAt."""
        c = self.config()
        obj = {"id": "target-bowl", "asset": {"dimensions": [0.08, 0.08, 0.08]}}
        scenario = {"objects": [obj]}
        # Obstacle covers placeAt but sits outside the tip footprint (~0.415, 0).
        # X half-extent must stay below tip_x−placeAt_x−proxy_radius (~0.0586).
        c["room"] = {
            "objects": [
                {
                    "position": [0.30, 0.0, 0.95],
                    "size": [0.10, 0.12, 0.12],
                    "enabled": True,
                }
            ]
        }
        carry = {
            "objectId": "target-bowl",
            "pickTime": 0,
            "placeTime": 1.0,
            "pickAt": [0.30, 0, 0.95],
            "placeAt": [0.30, 0.0, 0.95],
            "carryOffset": [0, 0, 0.05],
        }
        replay = {
            "robot": "stretch",
            "carried": [carry],
            "frames": [
                # Tip at armExtension 0 is ~0.415 m along +X — clear of the obstacle.
                {"time": 0.0, "position": [0, 0.02, 0], "yaw": 0, "armExtension": 0},
                {"time": 0.9, "position": [0, 0.02, 0], "yaw": 0, "armExtension": 0},
            ],
        }
        self.assertIsNotNone(e.carried_collision(c, scenario, replay))

    def test_prepared_assets_have_serverless_hash_fallback(self):
        """Every prepared asset must hash without model.glb for Vercel preview."""
        from pathlib import Path
        from pipeline.simready import prepared_assets

        for asset in prepared_assets():
            self.assertTrue(
                asset.get("geometrySha256"),
                f"{asset['id']} needs geometrySha256 for serverless freeze",
            )
            self.assertEqual(
                e.asset_content_hash(asset, Path("/tmp/missing-prepared-cache")),
                asset["geometrySha256"],
            )
        book = next(a for a in prepared_assets() if a["id"] == "morpheus_book")
        self.assertTrue(book["geometrySha256"])

    def test_freeze_records_asset_ids(self):
        """Frozen configs must retain assetIds so re-freeze keeps the same pool."""
        from unittest.mock import patch

        asset = {"id": "bowl-only", "category": "bowl", "dimensions": [0.1, 0.1, 0.1]}
        base = {
            "environmentRevision": "rev",
            "seed": 1,
            "repetitions": 1,
            "distractors": 0,
            "tasks": ["bowl"],
            "robots": ["stretch"],
            "edgeMargin": 0.02,
            "gap": 0.01,
            "surfaces": [
                {
                    "id": "sink",
                    "kind": "sink",
                    "height": 0.7,
                    "bounds": [0, 0, 1, 1],
                    "reviewed": True,
                }
            ],
            "destinationIds": {"bowl": "sink"},
            "targetIds": {"bowl": None},
            "assets": [asset, {"id": "cup-x", "category": "cup", "dimensions": [0.1, 0.1, 0.1]}],
            "source": {"revision": "src", "replacements": []},
        }
        body = {**base, "assetIds": ["bowl-only"]}

        class FakeWorld:
            mesh = {
                "plane": (0, 0, 0),
                "xs": __import__("numpy").array([0.0, 1.0]),
                "ys": __import__("numpy").array([0.0, 1.0]),
                "surface": __import__("numpy").zeros((2, 2)),
                "top": __import__("numpy").zeros((2, 2)),
            }

        with (
            patch.object(e, "defaults", return_value=dict(base)),
            patch.object(e, "digest", return_value="deadbeef"),
            patch.object(e, "implementation_identity", return_value={"code": "x"}),
            patch.object(e, "EnvironmentStore") as store,
            patch.object(e, "World", return_value=FakeWorld()),
            patch("pipeline.room_mesh.GLB") as glb,
            patch.object(e, "asset_content_hash", return_value="hash"),
        ):
            store.return_value.snapshot.return_value = {"scene": {"objects": []}}
            glb.read_bytes.return_value = b"collider"
            frozen = e.freeze(body)
        self.assertEqual(frozen["assetIds"], ["bowl-only"])
        self.assertEqual([a["id"] for a in frozen["assets"]], ["bowl-only"])

    def test_asset_hashes_fall_back_to_geometry_sha(self):
        """When model.glb is absent, freeze must use the prepared metadata geometrySha256."""
        import hashlib
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            present = cache / "prepared" / "bowl-a"
            present.mkdir(parents=True)
            (present / "model.glb").write_bytes(b"mesh-bytes")
            self.assertEqual(
                e.asset_content_hash({"id": "bowl-a", "geometrySha256": "meta"}, cache),
                hashlib.sha256(b"mesh-bytes").hexdigest(),
            )
            self.assertEqual(
                e.asset_content_hash({"id": "bowl-b", "geometrySha256": "meta-b"}, cache),
                "meta-b",
            )
            with self.assertRaises(FileNotFoundError):
                e.asset_content_hash({"id": "bowl-c"}, cache)


if __name__ == "__main__":
    unittest.main()
