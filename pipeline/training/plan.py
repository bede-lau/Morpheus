"""Closed action vocabulary shared by the planner and the independent verifier."""
import re

MAX_REQUEST = 4096
MAX_STEPS = 12
WAITS = tuple(f"wait{i}" for i in range(1, 6))
PUSHES = ("push6", "push12", "push18")
NAV = ("approach", "halfway", "home")
ACTIONS = NAV + PUSHES + WAITS
EXAMPLES = {
    "g1": "Walk halfway toward the mug, hold for one second, approach the mug, back up to halfway, then approach the mug again.",
    "go2": "Make three round trips to the bowl, returning to the starting point after every visit.",
    "stretch": "Push the bowl 6 cm, wait one second, push another 6 cm, wait one second, then push the final 6 cm into the ring.",
}
CAPABILITIES = {"g1": ("mug", "bowl"), "go2": ("mug", "bowl"), "stretch": ("bowl",)}


def validate(robot, prop, steps):
    if robot not in CAPABILITIES or prop not in CAPABILITIES[robot]:
        raise ValueError("Choose one object supported by this robot.")
    if not isinstance(steps, (tuple, list)) or not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError(f"Use between 1 and {MAX_STEPS} explicit steps.")
    last = None
    for step in steps:
        if not isinstance(step, str) or step not in ACTIONS:
            raise ValueError("An action is outside the supported skills.")
        if step in WAITS:
            if last is None:
                raise ValueError("Move to a target before holding there.")
            continue
        if robot == "stretch":
            if step not in PUSHES or (last and PUSHES.index(step) <= PUSHES.index(last)):
                raise ValueError("Stretch can only slide forward to 6, 12 or 18 cm.")
        elif step not in NAV or step == last or (step == "home" and last is None):
            raise ValueError("Choose a different reachable destination for each move.")
        last = step
    return tuple(steps)


def verify_request(request, robot, prop, steps):
    validate(robot, prop, steps)
    # Fail closed on the most common lossy translations before the language audit.
    names = set(re.findall(r"\b(bowl|mug)s?\b", request.lower()))
    if names and names != {prop}:
        raise ValueError("Use one named object per simulation.")
    numbered = re.findall(r"(?<!\w)(\d{1,3})[.)]\s+", request)
    if len(numbered) >= 2 and list(map(int, numbered)) == list(range(1,len(numbered)+1)) and len(steps)<len(numbered):
        raise ValueError("The planned steps do not cover every numbered instruction.")
    if robot != "stretch" and re.search(r"\b(push|slide|shove)\b",request,re.I):
        raise ValueError("This robot supports navigation only.")
    count = re.search(r"\b(one|two|three|four|five|six|\d+)\s+(?:complete\s+)?(?:round[ -])?trips?\b", re.sub(r"\b(?:do not|don.t|never)\b[^.!?]*", "", request.lower()))
    if count:
        word = count[1]
        n = int(word) if word.isdecimal() else ("one","two","three","four","five","six").index(word)+1
        if steps.count("home") != n or steps.count("approach") != n:
            raise ValueError("The number of planned round trips differs from the request.")
    if re.search(r"\b(pick up|lift|pour|grasp|carry|release|wipe|open the|close the)\b", request, re.I):
        raise ValueError("That manipulation is unavailable. No steps were run.")


def legacy_steps(task):
    if isinstance(task, str):
        return {"slide": ("push18",), "approach": ("approach",), "return": ("approach", "home")}[task]
    return tuple(task)
