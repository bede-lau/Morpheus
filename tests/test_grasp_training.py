"""Properties of the grasp trainer that need no trained weights."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from pipeline.training import grasp_model, train_grasp as T
from pipeline.training.policy_interface import Target
from pipeline.training.policy_rig import G1


def block(size=1.):
    """The visible top and front of a small box, with a neighbour beside it."""
    grid = lambda x,y,z: np.stack(np.meshgrid(x,y,z),axis=-1).reshape(-1,3)
    points = np.concatenate((grid(np.linspace(-.03,.03,16),np.linspace(-.02,.02,12),(.05,)),
                             grid((-.03,),np.linspace(-.02,.02,12),np.linspace(.003,.05,12))))
    return Target(points*size,0.,(0.,0.,.03*size),grid(np.linspace(-.02,.02,8),(.09,.10),(.03,.04))*size,np.empty((0,3)))


def scaled(rig, k):
    """The same hand built ``k`` times as large."""
    grow = lambda v: tuple(float(x)*k for x in v)
    return replace(rig,name="scaled",low=grow(rig.low),high=grow(rig.high),jaw_max=rig.jaw_max*k,opening=rig.opening*k,
                   boxes=tuple((grow(c),grow(h)) for c,h in rig.boxes),home=grow(rig.home))


class RobotTests(unittest.TestCase):
    """The trainer works from a Rig, so that another hand can use it."""
    reach = replace(G1,low=(-1.,-1.,-1.),high=(1.,1.,1.))

    def test_a_smaller_hand_sees_a_smaller_object_as_the_large_hand_sees_a_large_one(self):
        k = .5
        small = scaled(self.reach,k)
        a,b = grasp_model.candidates(block(),self.reach),grasp_model.candidates(block(k),small)
        self.assertGreater(len(a),50)
        np.testing.assert_allclose(b[:,:3],a[:,:3]*k,atol=2e-4)
        np.testing.assert_allclose(b[:,3],a[:,3],atol=1e-9)
        # Offset from the cell edges, where rounding could go either way.
        grasps = np.array([[.0013,.0017,.0231,.2],[-.0121,.0073,.0312,1.1]])
        for x,y in zip(grasp_model.features(block(),grasps,self.reach),
                       grasp_model.features(block(k),grasps*(k,k,k,1.),small)):
            np.testing.assert_allclose(x,y,atol=1e-4)

    def test_training_takes_its_hand_from_the_robot(self):
        """Shapes, reach and jaw travel all follow the robot record. Nothing falls back to the G1."""
        base = T.g1()
        issued = []

        def command(setpoint):
            issued.append(setpoint)
            return base.command(setpoint)

        narrow = replace(base,rig=replace(base.rig,name="narrow",jaw_max=.050,high=(.62,.4,.4)),command=command,size=.8)
        seed = next(s for s in range(61_990_000,61_990_020) if T.examples(s,narrow) is not None)
        issued.clear()
        T.examples(seed,narrow)
        self.assertEqual(max(s.jaw for s in issued),.050)
        self.assertLess(max(s.tool[0] for s in issued),.62+.02)
        largest = lambda robot: max(max(p["size"])*i["scale"] for i in T.scene(seed,robot) for p in i["parts"])
        self.assertAlmostEqual(largest(narrow),.8*largest(base),places=6)
        self.assertNotEqual(T.recipe(narrow),T.recipe(base))

    def test_weights_are_kept_apart_by_hand(self):
        self.assertEqual(grasp_model.path(G1),grasp_model.path())
        self.assertNotEqual(grasp_model.path(replace(G1,name="other")),grasp_model.path(G1))


class FetchTest(unittest.TestCase):
    """The checked download of the tested weights, from a server on this machine instead of the release page."""
    def test_only_the_tested_file_is_installed_and_every_failure_is_one_sentence(self):
        from pipeline.training import prepare_vision as P
        with tempfile.TemporaryDirectory() as folder:
            source,root = Path(folder)/"published",Path(folder)/"assets"
            source.mkdir()
            target = root/"manipulation/grasp-v2.pt"
            listed = json.dumps({"manipulation/grasp-v2.pt":hashlib.sha256(b"tested").hexdigest()})
            quiet = type("Quiet",(SimpleHTTPRequestHandler,),dict(log_message=lambda *a:None))
            server = ThreadingHTTPServer(("127.0.0.1",0),partial(quiet,directory=source))
            threading.Thread(target=server.serve_forever,daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            def fetch(port=server.server_port):
                with mock.patch.object(P,"ROOT",root), mock.patch.object(P,"WEIGHTS",f"http://127.0.0.1:{port}/"), \
                        mock.patch.object(P.Path,"read_text",return_value=listed), mock.patch("sys.argv",["x","--model","manipulation"]), \
                        redirect_stdout(io.StringIO()):
                    P.main()
            def refused(words):
                before = target.read_bytes() if target.exists() else None
                with self.assertRaises(SystemExit) as caught:
                    fetch()
                self.assertRegex(str(caught.exception),words)
                self.assertNotIn("\n",str(caught.exception))
                self.assertEqual(target.read_bytes() if target.exists() else None,before)
                self.assertEqual([p.name for p in target.parent.iterdir()],[target.name] if before is not None else [])     # nothing partial
            refused(r"^grasp-v2.pt could not be downloaded from http://\S+ \(.*404")
            (source/"grasp-v2.pt").write_bytes(b"something else")
            refused("^grasp-v2.pt was not installed, because the file at .* is not the tested one")
            (source/"grasp-v2.pt").write_bytes(b"tested")
            fetch()
            self.assertEqual(target.read_bytes(),b"tested")
            target.write_bytes(b"cut off")
            (source/"grasp-v2.pt").write_bytes(b"something else")
            refused("is not the tested one")
            (source/"grasp-v2.pt").write_bytes(b"tested")
            fetch()
            self.assertEqual((target.read_bytes(),target.with_suffix(".replaced").read_bytes()),(b"tested",b"cut off"))

    def test_an_arm_without_published_weights_says_so(self):
        from pipeline.training.so101_rig import SO101
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(grasp_model,"ROOT",Path(folder)):
            with self.assertRaises(grasp_model.ModelMissing) as caught:
                grasp_model.load(rig=SO101)
        self.assertEqual(str(caught.exception),"The robot did not move, because its grasp weights (grasp-so101.pt) are missing: "
                         "they are not published, and docs/ADDING_A_ROBOT.md says how to train them for so101.")


def surface(width, length, height, yaw=0.):
    """Top and near side of a box at (.6, 0), as a head camera sees it."""
    grid = lambda x,y,z: np.stack(np.meshgrid(x,y,z),axis=-1).reshape(-1,3)
    a,b = np.linspace(-width/2,width/2,40),np.linspace(-length/2,length/2,50)
    points = np.concatenate((grid(a,b,(height,)),grid((-width/2,),b,np.linspace(.003,height,14))))
    c,s = math.cos(yaw),math.sin(yaw)
    points[:,:2] = points[:,:2]@np.array(((c,s),(-s,c)))+(.6,0.)
    return Target(points-(0,0,.178),-.178,(.6,0.,-.15),np.empty((0,3)),np.empty((0,3)))


class CandidateTests(unittest.TestCase):
    def fitting(self, target):
        """Candidates whose open fingers and palm come down beside the object, not onto it."""
        rows = grasp_model.candidates(target,G1)
        keep = []
        for row in rows:
            p = grasp_model.frame(target.points,row)
            keep.append(not any(np.any(np.all(np.abs(p[:,:2]-c[:2])<h[:2],axis=1)&(p[:,2]>c[2]-h[2])) for c,h in G1.boxes))
        return rows[np.array(keep,bool)] if len(rows) else rows

    def test_a_wide_box_at_any_angle_gets_grasps_that_fit_around_it(self):
        """The old fixed offsets left at most a few for an 85 mm box, and none that a small error would not spoil."""
        for yaw in np.arange(0.,math.pi/2,.13):
            with self.subTest(yaw=round(float(yaw),2)):
                target = surface(.085,.14,.075,yaw)
                rows = self.fitting(target)
                self.assertGreater(len(rows),20)
                inside = grasp_model.features(target,rows,G1)[1][:,2:4].min(axis=1)/10
                self.assertGreater(inside.max(),.006)       # room left on the tighter side, in meters

    def straight(self, rows):
        """Those that grip two opposite sides. A corner fits between the fingers whatever the size of the box."""
        off = np.abs(np.remainder(rows[:,3]+math.pi/4,math.pi/2)-math.pi/4)
        return rows[off<.1]

    def test_what_cannot_fit_gets_no_grasp_on_its_sides(self):
        self.assertEqual(len(self.straight(grasp_model.candidates(surface(.13,.13,.12),G1))),0)

    def test_the_hand_may_grip_the_narrow_part_above_a_wide_base(self):
        base,neck = surface(.13,.13,.03),surface(.05,.05,.10)
        target = replace(base,points=np.concatenate((base.points,neck.points[neck.points[:,2]>-.178+.03])))
        rows = self.straight(grasp_model.candidates(target,G1))
        self.assertGreater(len(rows),0)
        self.assertGreater(rows[:,2].min()-.014,-.178+.028)


class InputTests(unittest.TestCase):
    def ball(self, z, across=0.):
        """The upper side of a ball of 30 mm radius, gripped at height ``z`` above its widest part."""
        a,b = (v.ravel() for v in np.meshgrid(np.linspace(0,math.tau,90),np.linspace(0,math.pi/2,40)))
        points = .03*np.stack((np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)),axis=1)+(.6,0.,-.148)
        target = Target(points,-.178,(.6,0.,-.148),np.empty((0,3)),np.empty((0,3)))
        return grasp_model.features(target,np.array([(.6-G1.boxes[1][0][0],-across,-.148+z,0.)]),G1)

    def test_a_grip_above_the_widest_part_can_be_told_from_one_below(self):
        above,below = (self.ball(z)[1][0]/10 for z in (.015,-.010))
        self.assertLess(above[11],0.)
        self.assertGreater(below[11]-above[11],.02)
        self.assertGreater(above[9]-above[10],.005)     # narrower at the upper half of the pads
        self.assertAlmostEqual(self.ball(0.,across=.01)[1][0][8]/10,.01,delta=.002)

    def test_mirroring_the_inputs_is_the_same_as_mirroring_the_object(self):
        (maps,left),(other,right) = self.ball(0.,.01),self.ball(0.,-.01)
        swap,sign = grasp_model.MIRROR
        np.testing.assert_allclose(left[:,list(swap)]*sign,right,atol=.02)


class SteadyTests(unittest.TestCase):
    def test_a_lone_high_score_loses_to_a_good_neighbourhood(self):
        """The scorer rated single grasps across a cup's handle as high as those around its body, and they slipped."""
        good = np.array([(.6+.007*i,.007*j,-.15,.26*k) for i in range(3) for j in range(3) for k in range(2)])
        poor = good+(.10,0.,0.,0.)
        scores = np.concatenate((np.full(len(good),.7),np.full(len(poor),.3)))
        scores[len(good)+8] = .9
        rows = np.concatenate((good,poor))
        self.assertLess(np.argmax(grasp_model.steady(rows,scores,G1)),len(good))
        turned = np.array([(.6,0.,-.15,math.pi-.05),(.6,0.,-.15,-math.pi+.05)])      # the same wrist angle, nearly
        close = grasp_model.steady(turned,np.array([0.,1.]),G1)
        self.assertGreater(close[0],.4)


class VariationTests(unittest.TestCase):
    def test_training_varies_the_grip_the_weight_and_the_balance(self):
        """MuJoCo uses the larger friction of two surfaces, so changing only the objects never weakened a grip."""
        robot = T.g1()
        items = T.scene(T.SEEDS+7,robot)
        grips,centres = set(),set()
        for seed in range(6):
            bench = robot.bench(items)
            before = bench.model.body_ipos[bench.props[0]].copy()
            T.vary(bench,items,np.random.default_rng(seed))
            pad = bench.model.geom_friction[bench.jaws[0],0]
            self.assertTrue(1.1<=pad<=1.6)
            grips.add(round(float(pad),3))
            centres.add(tuple(np.round(bench.model.body_ipos[bench.props[0]]-before,5)))
        self.assertEqual((len(grips),len(centres)),(6,6))
        kinds,widths = set(),[]
        for seed in range(300):
            kind,parts = T.shape(np.random.default_rng(seed))
            kinds.add(kind)
            if kind=="box":
                widths.append(2000*min(parts[0]["size"][:2]))
        self.assertEqual(kinds,set(T.SHAPES))
        self.assertLess(min(widths),35)
        self.assertGreater(max(widths),104)

    def test_held_out_families_and_stations_never_reach_training(self):
        split = json.loads((Path(__file__).resolve().parents[1]/"scripts/grasp-split.json").read_text())
        self.assertFalse(set(split["held_out"]["families"])&(set(T.SHAPES)|set(split["development"]["families"])))
        self.assertNotIn("gallery",split["development"]["stations"])
        low,high = (int(v) for v in split["training"]["scene_seeds"].split(" to "))
        self.assertTrue(low==T.SEEDS<high<split["held_out"]["first_seed"])
        self.assertLess(split["development"]["first_seed"]+100_000,low)


class HoldTests(unittest.TestCase):
    def outcome(self, size, *, friction=1.6, height=.5, mass=.15, slick=False):
        from pipeline.training.semantic_scene import _piece

        robot = T.g1()
        a,b,h = size
        item = dict(category="shape",kind="box",xy=(1.15,.86),yaw=0.,scale=1.,mass=mass,friction=min(.1,friction),rgba=(.5,.5,.5,1.),
                    parts=[_piece("box",(a,b,h),(0,0,h))])
        bench = robot.bench([item])
        bench.model.geom_friction[list(bench.jaws),0] = friction
        if slick:                   # the simulator uses the higher friction of the two surfaces
            bench.model.geom_friction[list(bench.parts[bench.props[0]]),0] = friction
        x,y,z = robot.to_base((1.15,.86,.67+max(.017,2*h*height)))
        return T.rollout(bench,(x+.011,y,z,0.),0,np.random.default_rng(3),robot)

    def test_a_label_means_a_lasting_hold_and_not_only_a_short_lift(self):
        # Sound grips count whatever the weight of the object, though all of them sink a little in the simulator.
        for size,mass in (((.03,.03,.04),.06),((.03,.03,.04),.2),((.02,.02,.05),.15)):
            self.assertEqual(self.outcome(size,mass=mass),(True,True,False))
        # About .031 carries this box between these pads, and the pushes need a little more. Below that it must fall, well above it must last.
        weak = [self.outcome((.03,.03,.04),friction=f,slick=True) for f in (.01,.02,.03)]
        self.assertFalse(any(lasting or held for lasting,held,_ in weak))
        self.assertEqual(self.outcome((.03,.03,.04),friction=.08,slick=True),(True,True,False))


class BudgetTests(unittest.TestCase):
    """The rollout budget is exact, and a stopped run carries on instead of starting again."""
    def part(self, first):
        rng = np.random.default_rng(first)
        n = int(rng.integers(5,20))
        return [rng.integers(-9,9,(n,*grasp_model.SHAPE)).astype(np.int8),rng.random((n,grasp_model.SCALARS)).astype(np.float32),
                rng.random((n,3))<.5,np.full(n,"box"),np.arange(n)+first*10]

    def test_exact_budget_and_resume(self):
        calls = []

        class Pool:
            def __init__(self, *args, **kwargs): pass
            def shutdown(self, **kwargs): pass
            def submit(pool, function, first):
                calls.append(first)
                return SimpleNamespace(result=lambda timeout=None: self.part(first))

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(T,"ProcessPoolExecutor",Pool), redirect_stdout(io.StringIO()):
            folder = Path(folder)/"data"
            whole,made = T.generate(folder,100,2,T.SEEDS)
            self.assertEqual((len(whole[2]),made["rollouts"]),(100,100))
            files = sorted(folder.glob("0*.npz"))
            kept = files[1].stat().st_mtime_ns
            files[-1].unlink()
            calls.clear()
            again,second = T.generate(folder,100,2,T.SEEDS)
            self.assertEqual(files[1].stat().st_mtime_ns,kept)
            self.assertGreaterEqual(min(calls),T.SEEDS+(len(files)-1)*T.PART)
            self.assertEqual(second["data_digest"],made["data_digest"])
            for a,b in zip(whole,again):
                np.testing.assert_array_equal(a,b)
            with mock.patch.object(T,"recipe",return_value="another recipe"), self.assertRaises(SystemExit):
                T.generate(folder,100,2,T.SEEDS)


class NumberTests(unittest.TestCase):
    def test_the_scorer_learns_from_the_numbers_and_not_only_from_the_maps(self):
        """Round objects hold at half height. The maps show that badly, and the scorer once ignored the number."""
        rng = np.random.default_rng(0)
        n = 4000
        scalars = rng.normal(0,.2,(n,grasp_model.SCALARS)).astype(np.float32)
        scalars[:,6] = rng.random(n)
        good = np.abs(scalars[:,6]-.5)<.15
        data = [rng.integers(-60,60,(n,*grasp_model.SHAPE)).astype(np.int8),scalars,np.stack((good,good,~good),1),
                np.full(n,"ball"),np.arange(n)//14*10]
        with redirect_stdout(io.StringIO()):
            _,report = T.fit(data,members=1,epochs=8,device="cpu")
        self.assertGreater(report["auc"],.9)


class DeterminismTests(unittest.TestCase):
    def test_a_small_training_run_repeats_exactly_and_learns(self):
        """Six real scenes, simulated and trained on twice."""
        def once():
            rows = [r for r in map(T.examples,range(T.SEEDS+300,T.SEEDS+306)) if r is not None]
            data = [np.concatenate(c) for c in zip(*rows)]
            data[4] = np.arange(len(data[4]))*10        # one scene each, so that both halves of the split have some
            with redirect_stdout(io.StringIO()):
                return data,*T.fit(data,members=1,epochs=80,device="cpu")

        (data,states,report),(again,repeated,_) = once(),once()
        self.assertEqual(T._digest(data),T._digest(again))
        for name,value in states[0].items():
            np.testing.assert_array_equal(value.numpy(),repeated[0][name].numpy(),err_msg=name)
        lasting = data[2][:,0]
        self.assertTrue(.02<lasting.mean()<.98)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/"small.pt"
            grasp_model.save(states,report,file,G1)
            model = grasp_model.load(file)
            self.assertEqual(len(model.digest),64)
            maps,scalars = model.torch.from_numpy(data[0]).float()*T.STEP,model.torch.from_numpy(data[1])
            with model.torch.inference_mode():
                p = model.members[0](maps,scalars)[:,0].numpy()
            self.assertGreater(p[lasting].mean(),p[~lasting].mean()+.5)
            with self.assertRaises(grasp_model.ModelMissing):
                grasp_model.load(file,replace(G1,name="other hand"))


class WorkerTests(unittest.TestCase):
    """On Python 3.12, max_tasks_per_child leaves a pool with no workers and a main process that waits for ever."""
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("benchmark_grasps",Path(__file__).parents[1]/"scripts/benchmark-grasps.py")
        cls.bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.bench)

    def test_every_job_finishes_when_the_workers_are_replaced(self):
        done = list(self.bench.finished(abs,range(-7,0),2,60,time.time()+90,each=1))
        self.assertEqual(sorted(done),list(range(1,8)))

    def test_a_job_that_never_ends_stops_the_run(self):
        began = time.time()
        with self.assertRaises(TimeoutError):
            list(self.bench.finished(time.sleep,[120],1,3,time.time()+90))
        self.assertLess(time.time()-began,30)

    def test_the_trainer_replaces_its_workers_and_goes_on(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(T,"RECYCLE",1), mock.patch.object(T,"STALL",60), \
             mock.patch.object(T,"_part",_no_grasps), mock.patch.object(T,"_start",_nothing), redirect_stdout(io.StringIO()):
            data,about = T.generate(Path(folder),12,2,0)
        self.assertEqual((len(data[2]),about["scenes"]),(12,6*T.PART))


class AdoptionTests(unittest.TestCase):
    """The rule that decides whether the retrained policy replaces the first one."""
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("benchmark_grasps",Path(__file__).parents[1]/"scripts/benchmark-grasps.py")
        cls.bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.bench)

    def rows(self, kind, failed=(), code="slip", moved=()):
        plan = self.bench.jobs("adoption_moves") if kind=="moves" else self.bench.jobs("adoption_lifts")+self.bench.jobs("held_out")
        return [dict(seed=j["seed"],success=i not in failed,code=code if i in failed else None,contact=False,
                     motion=.02 if i in moved else 0.,held_out=[]) for i,j in enumerate(plan)]

    def judge(self, old_moves=range(60), new_moves=range(20), old_lifts=range(9), new_lifts=range(9), **new):
        return self.bench.adopt(self.rows("moves",old_moves),self.rows("moves",new_moves,**new),
                                self.rows("lifts",old_lifts),self.rows("lifts",new_lifts))

    def test_every_condition_is_needed(self):
        self.assertTrue(self.judge()["adopt"])
        for change,broken in ((dict(new_moves=range(41)),"moves"),(dict(new_lifts=range(26)),"lifts"),
                              (dict(moved=(100,)),"neighbours"),(dict(code="carry_lost"),"lost_carries")):
            verdict = self.judge(**change)
            self.assertFalse(verdict["adopt"])
            self.assertEqual([k for k,met in verdict["met"].items() if not met],[broken])

    def test_nothing_runs_without_the_kitchen_scan(self):
        with tempfile.TemporaryDirectory() as folder:
            folder,out = Path(folder),Path(folder)/"rows.jsonl"
            for name in self.bench.SCAN[1:]:
                (folder/name).parent.mkdir(parents=True)
                (folder/name).touch()
            errors = io.StringIO()
            with mock.patch("sys.argv",["benchmark","--root",str(folder),"--out",str(out)]), redirect_stderr(errors), self.assertRaises(SystemExit):
                self.bench.main()
            self.assertIn("mesh-grid.npz",errors.getvalue())
            self.assertFalse(out.exists())

    def test_scenes_that_were_replaced_cannot_be_run(self):
        with tempfile.TemporaryDirectory() as folder:
            out,errors = Path(folder)/"rows.jsonl",io.StringIO()
            with mock.patch("sys.argv",["benchmark","--split","adoption_moves","--root",folder,"--out",str(out)]), redirect_stderr(errors), self.assertRaises(SystemExit):
                self.bench.main()
            self.assertIn("Do not run adoption_moves",errors.getvalue())
            self.assertFalse(out.exists())

    def test_a_missing_or_repeated_scene_is_not_judged(self):
        good = self.rows("moves"),self.rows("moves"),self.rows("lifts")
        for bad in (self.rows("lifts")[1:],self.rows("lifts")+self.rows("lifts")[:1]):
            with self.assertRaises(ValueError):
                self.bench.adopt(*good,bad)

    def test_the_scenes_are_new_and_do_not_overlap(self):
        names = "development","check","held_out","adoption_moves","adoption_lifts"
        seeds = [j["seed"] for name in names for j in self.bench.jobs(name)]
        self.assertEqual(len(seeds),len(set(seeds)))
        self.assertTrue(all(j["place"] for j in self.bench.jobs("adoption_moves")))


def _nothing(*args):
    pass


def _no_grasps(first):
    """Two labelled grasps, as cheap as possible."""
    return [np.zeros((2,*grasp_model.SHAPE),np.int8),np.zeros((2,grasp_model.SCALARS),np.float32),np.zeros((2,3),bool),
            np.zeros(2,np.int64),np.zeros(2,np.int64)]


if __name__=="__main__":
    unittest.main()
