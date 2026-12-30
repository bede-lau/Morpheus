"""Write the two chore rooms: python tests/fixtures/chore_rooms/make.py

The room shells and the scan writer come from scripts/make-room-fixtures.py. Masses differ so that grading can tell
the objects apart in the physics model.
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _item(ident, position, dimensions, shape, rgba, mass):
    return dict(id=ident.replace(" ", "-"), label=ident, position=position, dimensions=dimensions, shape=shape,
                rgba=(*rgba, 1), massKg=mass)


def _objects(z, spots):
    mug, sponge, soap = spots
    return [
        _item("blue mug", (*mug, z + .045), (.07, .07, .09), "cylinder", (.12, .28, .80), .17),
        _item("sponge", (*sponge, z + .015), (.08, .05, .03), "box", (.92, .80, .18), .06),
        _item("soap", (*soap, z + .02), (.06, .04, .04), "box", (.30, .72, .38), .12),
    ]


def build(folder=HERE):
    spec = importlib.util.spec_from_file_location("make_room_fixtures", HERE.parents[2] / "scripts/make-room-fixtures.py")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    galley, reading = base.ROOMS["galley"], base.ROOMS["reading-room"]
    def shell(room, names):
        return [s for s in room["solids"] if s[0] in names]
    base.ROOMS["chore-galley"] = dict(
        galley, title="Chore galley", seed=71000001, proposals=[],
        solids=shell(galley, ("floor", "wall_back", "wall_side", "counter", "fridge")) + [
            ("sink", (.30, 1.02, .915), (.20, .20, .03), (.70, .72, .75), .01),
            ("table", (-.45, .95, .905), (.20, .24, .01), (.25, .18, .12), .01),
        ],
        items=_objects(.90, ((-.15, .92), (.02, .86), (.13, .98))),
    )
    base.ROOMS["chore-reading"] = dict(
        reading, title="Chore reading room", seed=71000002, proposals=[],
        solids=shell(reading, ("floor", "wall_back", "bookcase", "sofa", "low_table")) + [
            ("sink", (.06, .36, .475), (.18, .18, .03), (.70, .72, .75), .01),
            ("table", (-.18, -.32, .465), (.22, .22, .01), (.25, .18, .12), .01),
        ],
        items=_objects(.46, ((.05, -.14), (.08, .12), (-.14, .05))),
    )
    for name in ("chore-galley", "chore-reading"):
        base.make(name, folder)


if __name__ == "__main__":
    folder = HERE.parents[2] / ".morpheus/qa/chore_rooms"
    folder.mkdir(parents=True, exist_ok=True)
    build(folder)
