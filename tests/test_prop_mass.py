import math
import unittest

from pipeline.training import kitchen_manipulation_physics as physics
from pipeline.training import semantic_scene


def bench(kind):
    props = semantic_scene.scene(63000000, categories=(kind,))
    return props[0], physics.ManipulationBench(
        [dict(type="lift")], dict(semantic_objects=props, object={}, hinge={}, station="kitchen"))


class PropMassTests(unittest.TestCase):
    def test_every_part_weighs_by_its_volume(self):
        for kind, parts in semantic_scene._props().items():
            shared = [part for part in semantic_scene._flat_rest(list(parts)) if not part.get("invisible")]
            density = [part["mass_share"]/semantic_scene._volume(part) for part in shared]
            with self.subTest(kind):
                self.assertLess(max(density)/min(density), 1.0001)

    def test_a_cylinder_has_the_volume_of_a_cylinder(self):
        part = semantic_scene._piece("cylinder", (.003, .009), (0, 0, 0))
        self.assertAlmostEqual(semantic_scene._volume(part), math.pi*.003**2*.018, places=12)

    def test_an_apple_balances_at_its_middle_and_not_at_its_stem(self):
        prop, scene = bench("apple")
        body = scene.props[0]
        middle = float(scene.model.geom_pos[scene.parts[body][0]][2])          # the flesh, not the stem
        self.assertAlmostEqual(float(scene.model.body_ipos[body][2]), middle, delta=.002)
        self.assertAlmostEqual(float(scene.model.body_mass[body]), prop["mass"], places=6)


if __name__ == "__main__":
    unittest.main()
