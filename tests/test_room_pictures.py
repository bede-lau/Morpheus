"""Pictures of the model that a person chose for an object. They help an unsure name and never replace it."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from pipeline.training import room_manipulation, room_pictures as pictures, semantic_ranking as ranking


def box(size=(.08, .05, .10)):
    corners = np.array([(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * size
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return corners[np.array(faces)]


def item(colour=(200, 60, 40)):
    return dict(asset="box", dimensions=(.08, .05, .10), rgba=(1, 0, 0, 1), triangles=box(), colours=np.tile(np.uint8(colour), (12, 1)))


class Eye:
    """Sees only how many pixels an object takes, so every picture of the box looks like the box."""
    def __init__(self):
        self.calls = 0

    def embed(self, crops):
        self.calls += len(crops)
        return np.tile((1., 0.), (len(crops), 1))


def test_pictures_differ_in_side_light_and_distance_and_show_the_whole_object():
    shots = pictures.pictures(item())
    assert len(shots) == 16 and len({s.tobytes() for s in shots}) == 16
    assert len({tuple(s[0, 0]) for s in shots}) == 3                  # three lamps
    for shot in shots:
        inside = np.any(shot != shot[0, 0], axis=-1)
        assert not inside[[0, -1]].any() and not inside[:, [0, -1]].any() and inside.mean() > .15


def test_another_lamp_keeps_the_colour_and_another_colour_does_not_pass():
    eye, album = Eye(), pictures.Album(item())
    lamp = pictures.photograph(item()["triangles"], item()["colours"], turn=17, height=48, distance=.6, light=(.2, .8, .5), tint=(.8, .7, .56))
    green = pictures.photograph(item()["triangles"], item((40, 200, 60))["colours"], turn=17, height=48, distance=.6, light=(.2, .8, .5), tint=(1, 1, 1))
    looks = album.alike([pictures.cut_out(lamp), pictures.cut_out(green)], eye)
    assert looks[0] == pytest.approx(1.) and looks[1] == -1.
    before = eye.calls
    pictures.Album(item()).alike([pictures.cut_out(lamp)], eye)
    assert eye.calls == before + 1                                    # the pictures were kept


class Asked:
    """Stands in for `Album`."""
    def __init__(self, looks):
        self.looks, self.asked = np.array(looks), 0

    def alike(self, crops, model):
        self.asked += 1
        return self.looks


@pytest.fixture
def scene(monkeypatch):
    """Two objects in view. The test gives the name match of the first one."""
    from tests.test_recognition_ranking import Model
    from types import SimpleNamespace
    thing = SimpleNamespace(grasp_cloud=(np.zeros((400, 3)), 0.), foreground=np.zeros((4, 4, 3), np.uint8), crop=None)
    monkeypatch.setattr(ranking, "views", lambda *a: (None, None))

    def ask(match, album):
        model = Model("jar", [match, {"book": 8.}])
        monkeypatch.setattr(ranking, "_embed", lambda *a: np.array(model.vectors))
        model.describe = lambda *a: model.request
        return ranking.select([thing, thing], "jar", None, None, None, model, album=album)
    return ask


def test_a_picture_counts_only_when_the_name_is_unsure_and_the_evidence_says_so(scene):
    sure, unsure, other = {"request": 9.}, {"request": 5., "soda can": 5.4}, {"request": 0., "soda can": 8.}
    album = Asked((.95, .5))
    picked, evidence = scene(sure, album)
    assert picked is not None and evidence["matched_by"] == "name" and not album.asked
    assert scene(unsure, None)[0] is None
    picked, evidence = scene(unsure, album)
    assert picked is not None and evidence["matched_by"] == "picture" and evidence["picture"] == dict(similarity=.95, limit=pictures.ALIKE)
    for looks in ((.86, .5), (.95, .94), (.5, .95), (-1., -1.)):      # not alike enough, two alike, the other one, another colour
        picked, evidence = scene(unsure, Asked(looks))
        assert picked is None and evidence["status"] == "absent" and "matched_by" not in evidence
    assert scene(other, album)[0] is None                             # it looks like the picture, but its name does not fit at all


def test_only_the_exact_label_of_an_object_with_a_model_has_pictures():
    import measured_room_actions as rooms
    place = room_manipulation.workplace(rooms.store_with("galley")[1])
    pictured = {o["category"] for o in place.items if o["pictured"]}
    assert all((place.album(n) is not None) == (n in pictured) for n in ("mug", "book"))
    assert place.album("blue mug") is None and place.album("spoon") is None
