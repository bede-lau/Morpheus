"""Properties of the grasp trainer that need no trained weights."""
from dataclasses import replace
import math
import unittest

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
        for x,y in zip(grasp_model.features(block(),grasps),
                       grasp_model.features(block(k),grasps*(k,k,k,1.),grasp_model.unit(small))):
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
        largest = lambda robot: max(max(p["size"])*i["scale"] for i in T.scene(seed,0.,robot) for p in i["parts"])
        self.assertAlmostEqual(largest(narrow),.8*largest(base),places=6)
        self.assertNotEqual(T.recipe(narrow),T.recipe(base))

    def test_weights_are_kept_apart_by_hand(self):
        self.assertEqual(grasp_model.path(G1),grasp_model.path())
        self.assertNotEqual(grasp_model.path(replace(G1,name="other")),grasp_model.path(G1))


if __name__=="__main__":
    unittest.main()
