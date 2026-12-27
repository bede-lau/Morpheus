"""Compile explicit kitchen instructions for the camera-guided trial."""
from dataclasses import dataclass
import re

from .kitchen import VISITS
from .plan import MAX_STEPS, MAX_REQUEST, WAITS
from .vision_match import EXAMPLE_LABEL, EXAMPLE_LABELS, SECOND_EXAMPLE_LABEL

TAUGHT_NAMES = {label.lower():label for label in EXAMPLE_LABELS}


@dataclass(frozen=True)
class CameraTask:
    query: str
    actions: tuple[str, ...]
    standoffs: tuple[tuple[str, float], ...]
    instructions: tuple[str, ...]
    targets: tuple[tuple[str, str], ...] = ()
    target_ranges: tuple[tuple[str, tuple[float, float]], ...] = ()
    returns: tuple[tuple[str, str], ...] = ()

    @property
    def rear_stops(self):
        return {"home",*(action for action,_ in self.returns)}

    @property
    def names(self):
        return tuple(dict.fromkeys(name for _,name in self.targets)) or (self.query,)

    @property
    def step_targets(self):
        """Waits retain the previous target. Mapped moves use the next visible target."""
        targets = dict(self.targets)
        rear = self.rear_stops
        current = self.query
        result = []
        for i,action in enumerate(self.actions):
            if action in rear:
                current = None
            elif action not in WAITS:
                current = next((targets[a] for a in self.actions[i:] if a in targets),current)
                if current is None:
                    current = next((targets[a] for a in self.actions[i::-1] if a in targets),self.query)
            result.append(current)
        return tuple(result)



def compile_camera_task(request, standoff):
    """Reject a partial translation before any trial or model starts."""
    if not isinstance(request, str) or not 1 <= len(request) <= MAX_REQUEST:
        raise ValueError("Enter an ordered kitchen task.")
    lines = [line.strip() for line in request.strip().lower().splitlines() if line.strip()]
    numbered = [re.fullmatch(r"(\d{1,2})[.)]\s+(.+)", line) for line in lines]
    if any(numbered):
        if not all(numbered) or [int(item[1]) for item in numbered] != list(range(1, len(lines)+1)):
            raise ValueError("Number every action in order, starting with 1.")
        instructions = tuple(" ".join(item[2].split()).removesuffix(".") for item in numbered)
    else:
        text = " ".join(" ".join(lines).split()).removesuffix(".")
        instructions = tuple(re.split(r",\s*(?:(?:and )?then\s+)?|\s+(?:and )?then\s+", text))
    if not 1 <= len(instructions) <= MAX_STEPS:
        raise ValueError(f"Enter 1 to {MAX_STEPS} actions in order, separated by commas or “then”.")
    actions = []
    distances = []
    targets = []
    returns = []
    visited = {}
    seen_distances = {}
    previous = None
    durations = dict(zip(("one", "two", "three", "four", "five"), range(1, 6)))
    for instruction in instructions:
        wait = re.fullmatch(r"(?:wait|hold)(?: for)? (one|two|three|four|five|[1-5]) seconds?", instruction)
        if wait and previous:
            duration = durations.get(wait[1], wait[1])
            actions.append(f"wait{duration}")
            continue
        if re.fullmatch(r"(?:return home|go home|(?:return|go back|come back) to (?:the )?start)",instruction):
            if previous in (None,"home"):
                raise ValueError("Walk to a stop before returning to the start.")
            previous = "home"
            actions.append(previous)
            seen_distances.clear()
            continue
        mapped_return = re.fullmatch(
            r"(?:return|go back|come back|back up) to (?:the )?("+"|".join(VISITS)+r")",instruction)
        recorded_return = re.fullmatch(
            r"(?:return|go back|come back|back up) to (?:the )?(?:(first|last) )?recorded stop near (?:the )?([a-z][a-z0-9 -]{0,47})",
            instruction)
        if mapped_return or recorded_return:
            name = mapped_return[1] if mapped_return else recorded_return[2]
            name = TAUGHT_NAMES.get(name,name)
            source = "mapped" if mapped_return else "visual"
            checkpoints = visited.get((source,name))
            if not checkpoints:
                raise ValueError(f"Visit the {name} before returning to its stop.")
            first = recorded_return is not None and recorded_return[1]=="first"
            checkpoint = checkpoints[0 if first else -1]
            if previous == checkpoint or dict(returns).get(previous) == checkpoint:
                raise ValueError("Move away from the checkpoint before returning to it.")
            previous = f"return{len(returns)+1}"
            actions.append(previous)
            returns.append((previous,checkpoint))
            seen_distances.clear()
            continue
        visit = re.fullmatch(r"(?:go|walk) to (?:the )?("+"|".join(VISITS)+r")", instruction)
        if visit:
            if visit[1] == previous:
                raise ValueError("Choose a different destination for each move.")
            previous = visit[1]
            actions.append(previous)
            visited[("mapped",previous)] = [previous]
            continue
        target = re.fullmatch(r"(?:(?:walk toward|approach|walk to|go to)|stop ([0-9](?:\.[0-9]{1,2})?) m short of)"
                              r" (?:(?:the|a|an) )?([a-z][a-z0-9-]*(?: [a-z][a-z0-9-]*){0,3})", instruction)
        if not target:
            raise ValueError(f"Unsupported action: “{instruction[:90]}”. Use a kitchen stop, an approach or a timed wait.")
        name = target[2]
        if len(name)>48 or re.search(r"\b(and|or|again|after|before|until|if|unless|while|when|without|except|never|please|don't)\b",name):
            raise ValueError("Name one floor object in each camera approach.")
        name = TAUGHT_NAMES.get(name,name)
        distance = float(target[1]) if target[1] else standoff
        if not standoff <= distance <= 1.70:
            raise ValueError(f"Choose a stopping distance from {standoff:.2f} to 1.70 m.")
        if name in seen_distances and distance>=seen_distances[name]:
            raise ValueError("Each later approach to the same object must use a closer stopping distance.")
        seen_distances[name] = distance
        previous = f"visual{len(distances)+1}"
        actions.append(previous)
        distances.append((previous,distance))
        targets.append((previous,name))
        visited.setdefault(("visual",name),[]).append(previous)
    if not targets:
        raise ValueError("Include an approach to a floor object.")
    names = {name for _,name in targets}
    if SECOND_EXAMPLE_LABEL in names and EXAMPLE_LABEL not in names:
        raise ValueError('Use “selected object” in a step before adding a second selected object to the task.')
    return CameraTask(targets[0][1],tuple(actions),tuple(distances),instructions,tuple(targets),
                      returns=tuple(returns))


def camera_target_ranges(task, room, standoff):
    """Bound target coordinates using the ordered forward and reverse constraints."""
    lower = {name:.02 for name in task.names}
    upper = {name:2.25 for name in task.names}
    lower[None] = upper[None] = 0.  # A mapped goal has no variable position.
    distances = dict(task.standoffs)
    returns = dict(task.returns)
    visited = {}
    previous_name, previous_offset = None, room.origin[1]
    legs = []
    for action,name in zip(task.actions,task.step_targets,strict=True):
        if action in WAITS:
            continue
        if action in returns:
            key,offset = visited[returns[action]]
        elif action in distances:
            key, offset = name,-distances[action]
            lower[key] = max(lower[key],room.origin[1]-.10-offset)
            upper[key] = min(upper[key],room.origin[1]+2.35-offset)
        else:
            mapped = room.targets[action]
            if not -.10 <= mapped <= 2.35:
                raise ValueError(f"The {action} is outside the first-person walking range.")
            key, offset = None,room.origin[1]+mapped
            if action != "home":
                lower[name] = max(lower[name],offset+standoff)
        # Ordinary visits advance by at least 3 cm. Explicit returns
        # reverse that constraint and end at a mapped or recorded checkpoint.
        if action in task.rear_stops:
            earlier,later,gap = key,previous_name,offset+.03-previous_offset
        else:
            earlier,later,gap = previous_name,key,previous_offset+.03-offset
        if earlier == later:
            if gap > 1e-9:
                raise ValueError("Order the stops from the entrance toward the back of the kitchen, or add a return.")
        else:
            legs.append((earlier,later,gap))
        previous_name, previous_offset = key, offset
        visited[action] = key,offset
    # Propagate both ends of the interval along directed difference constraints.
    # A positive cycle means no finite assignment can satisfy the instructions.
    for _ in lower:
        changed = False
        for earlier,later,gap in legs:
            if lower[later] < lower[earlier]+gap-1e-9:
                lower[later] = lower[earlier]+gap
                changed = True
            if upper[earlier] > upper[later]-gap+1e-9:
                upper[earlier] = upper[later]-gap
                changed = True
        if any(lower[key]>upper[key]+1e-9 for key in lower):
            break
        if not changed:
            return {name:(lower[name],upper[name]) for name in task.names}
    raise ValueError("These stops cannot fit in an ordered camera route with the requested stopping distances.")


def camera_target_range(task, room, standoff):
    return camera_target_ranges(task,room,standoff)[task.query]
