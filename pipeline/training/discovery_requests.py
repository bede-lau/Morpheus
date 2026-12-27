"""Local, strict discovery request grammar and published examples."""

import re

from .discovery_goals import at, avoid, compile_goals, in_region, left_of, row, separate
from .discovery_rooms import get_room
from .scan_room import pushed

EXAMPLES = {
    "kitchen": (
        "Push the red block to (0.90, -0.33)",
        "Put the red block 0.27 m left of the blue block",
        "Push the red block to (0.90, -0.33) and separate the red block and the blue block by at least 0.27 m",
        "Push the red block to (0.89, -0.34) and separate the red block and the blue block by at least 0.275 m",
    ),
    "workshop": ("Push the puck into the bin past the rail",),
    "studio": ("Push the cylinder into the marked zone and put the box right of the cylinder by 0.12 m",),
}

_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_OBJ = r"[a-z][a-z -]*?"


def parse_request(room, text):
    scene = get_room(room)
    if not isinstance(text,str) or not 1 <= len(text.strip()) <= 500 or not text.isascii():
        raise ValueError("Enter a discovery task of 1–500 characters")
    names = {item.name for item in scene.objects}

    def obj(name):
        name = re.sub(r"^the\s+", "", name.strip())
        if name not in names:
            name = re.sub(r" (?:blocks?|objects?|cubes?)$", "", name)
        if name not in names:
            raise ValueError(f"Unknown object: {name}")
        return name

    def route(suffix):
        if suffix is None:
            return []
        token = suffix.split()[-1]
        if not scene.obstacles or (token == "rail") != (scene.name == "workshop"):
            raise ValueError(f"This room has no {token}")
        return [avoid(rect) for rect,_ in scene.obstacles]

    text = " ".join(text.lower().strip().removesuffix(".").split())
    goals = []
    for clause in re.split(r"\s+and\s+(?=(?:push|put|place|line up|separate)\b)", text):
        m = re.fullmatch(rf"push ({_OBJ}) to\s*\(\s*({_NUM})\s*,\s*({_NUM})\s*\)(?: (around the obstacle|past the rail))?",clause)
        if m:
            x,y = float(m[2]),float(m[3])
            goals.extend([at(obj(m[1]),(x,y),.042),*route(m[4])])
            continue
        m = hasattr(scene,"cell") and re.fullmatch(rf"push ({_OBJ}) ({_NUM}) (cm|m) (?:to (?:the )?)?(left|right|forward|back)",clause)
        if m:
            name,metres = obj(m[1]),float(m[2])/(100 if m[3]=="cm" else 1)
            if not .05<=metres<=.5:
                raise ValueError("Push an object by 5 to 50 cm.")
            goals.append(at(name,pushed(scene,name,metres,m[4]),round(min(.042,.4*metres),4)))
            continue
        m = re.fullmatch(rf"(?:push|put|place) ({_OBJ}) into (?:the )?([a-z]+(?: [a-z]+)*?)(?: (around the obstacle|past the rail))?",clause)
        if m:
            region = "zone" if m[2]=="marked zone" else m[2]
            goals.extend([in_region(obj(m[1]),region),*route(m[3])])
            continue
        m = re.fullmatch(rf"(?:put|place) ({_OBJ}) ({_NUM}) m (left|right) of ({_OBJ})",clause)
        if m:
            a,b,gap,direction = obj(m[1]),obj(m[4]),float(m[2]),m[3]
            goals.append(left_of(a,b,gap) if direction=="left" else left_of(b,a,gap))
            continue
        m = re.fullmatch(rf"(?:put|place) ({_OBJ}) (left|right) of ({_OBJ}) by ({_NUM}) m",clause)
        if m:
            a,b,gap = obj(m[1]),obj(m[3]),float(m[4])
            goals.append(left_of(a,b,gap) if m[2]=="left" else left_of(b,a,gap))
            continue
        m = re.fullmatch(rf"line up ({_OBJ}(?:[, ]+[a-z-]+)*) along ([xy]) spaced ({_NUM}) m",clause)
        if m:
            groups = re.split(r",\s*(?:and )?|\s+and\s+",m[1])
            goals.append(row([obj(n) for n in groups],m[2],float(m[3])))
            continue
        m = re.fullmatch(rf"separate ({_OBJ}) and ({_OBJ}) by at least ({_NUM}) m",clause)
        if m:
            goals.append(separate(obj(m[1]),obj(m[2]),float(m[3])))
            continue
        raise ValueError(f"Could not parse discovery clause: {clause}")
    return compile_goals(scene,goals)[0]
