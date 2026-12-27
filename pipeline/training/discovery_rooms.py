"""Geometry and reset configurations for the supported G1 discovery bench."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Object:
    name: str
    xy: tuple
    shape: str
    radius: float
    half_height: float
    mass: float
    rgba: tuple

    @property
    def footprint(self):
        return self.radius * (2 ** .5 if self.shape == "box" else 1)


@dataclass(frozen=True)
class Room:
    name: str
    surface: tuple  # xmin, ymin, xmax, ymax
    height: float
    friction: float
    objects: tuple
    obstacles: tuple  # (rect, height above surface)
    regions: tuple  # (name, rect)
    jitter: float
    support: float = 0.


ROOMS = {
    "kitchen": Room(
        "kitchen", (.758, -.578, 1.418, .222), .710, .55, (
            Object("red", (.962, -.326), "box", .023, .025, .08, (.88, .16, .15, 1)),
            Object("green", (1.072, -.070), "box", .023, .025, .08, (.14, .74, .23, 1)),
            Object("blue", (1.213, -.370), "box", .023, .025, .08, (.12, .31, .94, 1)),
            Object("cylinder", (.940, .010), "cylinder", .025, .029, .11, (.95, .62, .15, 1)),
        ), (((1.090, -.266, 1.160, -.145), .075),), (), .012, .67,
    ),
    "workshop": Room(
        "workshop", (.52, .12, 1.34, .78), .775, .36, (
            Object("puck", (.940, .350), "cylinder", .033, .022, .24, (.91, .56, .12, 1)),
        ), (((.690, .425, .880, .460), .065),),
        (("bin", (.67, .49, 1.04, .71)),), .010,
    ),
    "studio": Room(
        "studio", (1.10, -.58, 1.87, .14), .465, .77, (
            Object("cylinder", (1.42, -.19), "cylinder", .027, .032, .09, (.64, .24, .83, 1)),
            Object("box", (1.62, -.34), "box", .023, .027, .12, (.12, .71, .80, 1)),
        ), (((1.23, -.39, 1.33, -.29), .095),),
        (("zone", (1.31, -.13, 1.55, .075)),), .012,
    ),
}


def get_room(room):
    if isinstance(room, Room):          # a work area made from a calibrated scan
        return room
    if not isinstance(room, str) or room not in ROOMS:
        raise ValueError("unknown discovery room")
    return ROOMS[room]
