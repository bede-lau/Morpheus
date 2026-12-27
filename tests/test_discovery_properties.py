"""Property tests for the discovery request grammar and goal predicates.

These only exercise parsing and geometry: no simulator, search or service.
Run from the repository root:
  "$HOME/Library/Application Support/Morpheus/mujoco-4.1.0/bin/python" -m pytest tests/test_discovery_properties.py
"""
import itertools

import pytest

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from pipeline.training.discovery_goals import inside, left_of, separate, touches, violations, workspace
from pipeline.training.discovery_rooms import ROOMS, get_room
from pipeline.training.discovery_requests import EXAMPLES, parse_request


ROOM_NAMES = sorted(ROOMS)
SAFE_TARGET = {"kitchen": "push the red block to (0.90, -0.33)", "workshop": "push the puck to (1.10, 0.20)",
               "studio": "push the cylinder to (1.60, 0.00)"}
JUNK = ("", " ", "and", "push", "push the red block", "push the red block to (1,)", "push the red block to (1, 2) and",
        "throw the red block to (1, 0)", "push the purple block to (1, 0)", "push the red block to (nan, 0)",
        "push the red block to (1, 0) and then stop", "push the red block to (1, 0); wait 2 s", "push red to (1, 0) twice")

# Four decimals, so the printed text and the parsed goal hold the same point.
point = st.tuples(st.floats(min_value=-5, max_value=5, allow_nan=False), st.floats(min_value=-5, max_value=5, allow_nan=False)
                  ).map(lambda xy: (round(xy[0], 4), round(xy[1], 4)))


def kinds(goals):
    return [g["kind"] for g in goals]


@settings(max_examples=40, suppress_health_check=[HealthCheck.too_slow])
@given(st.sampled_from(ROOM_NAMES), point)
def test_at_target_is_accepted_exactly_when_safe(room_name, xy):
    """A numeric target parses if and only if it is on the surface, in the workspace and clear of fixtures."""
    room, name = get_room(room_name), get_room(room_name).objects[0].name
    radius = room.objects[0].footprint
    safe = inside(xy, room.surface, radius) and inside(xy, workspace(room)) and not any(touches(xy, r, radius) for r, _ in room.obstacles)
    text = f"push the {name} to ({xy[0]}, {xy[1]})"
    if not safe:
        with pytest.raises(ValueError):
            parse_request(room_name, text)
        return
    goals = parse_request(room_name, text)
    assert kinds(goals) == ["at"]
    assert goals[0]["obj"] == name and tuple(goals[0]["xy"]) == xy


@settings(max_examples=30)
@given(st.sampled_from(ROOM_NAMES))
def test_route_clause_matches_the_room(room_name):
    """The rail belongs to the workshop alone; the obstacle to the other rooms."""
    room = get_room(room_name)
    base = SAFE_TARGET[room_name]
    assert parse_request(room_name, base)[0]["obj"] == room.objects[0].name
    for suffix, allowed in ((" around the obstacle", room_name != "workshop"), (" past the rail", room_name == "workshop")):
        if allowed:
            assert "avoid" in kinds(parse_request(room_name, base + suffix))
        else:
            with pytest.raises(ValueError):
                parse_request(room_name, base + suffix)
    assert "avoid" not in kinds(parse_request(room_name, base))


@settings(max_examples=25)
@given(st.permutations(["push the red block to (0.90, -0.33)", "put the blue block 0.12 m left of the red block",
                        "separate the green block and the blue block by at least 0.05 m"]))
def test_conjunction_order_does_not_matter(clauses):
    """Clauses joined by "and" compile to one goal set, whatever order they are typed in."""
    expected = parse_request("kitchen", " and ".join(clauses))
    assert sorted(kinds(expected)) == ["at", "left_of", "separate"]
    for order in itertools.permutations(clauses):
        assert parse_request("kitchen", " and ".join(order)) == expected
    # A single trailing period and extra whitespace are not part of the request.
    assert parse_request("kitchen", "  " + " and  ".join(clauses) + ". ") == expected


@settings(max_examples=40)
@given(st.sampled_from(ROOM_NAMES), st.sampled_from(JUNK))
def test_malformed_extra_clauses_are_rejected(room_name, junk):
    """Anything appended after a valid clause has to be a well-formed clause of its own."""
    valid = SAFE_TARGET[room_name]
    assert parse_request(room_name, valid)
    for text in (valid + " and " + junk, junk + " and " + valid, junk):
        with pytest.raises(ValueError):
            parse_request(room_name, text)


@settings(max_examples=30)
@given(st.sampled_from(ROOM_NAMES), point)
def test_unsafe_and_unknown_requests_are_rejected(room_name, xy):
    """Off-surface numbers, unknown objects and unknown regions never produce goals."""
    room = get_room(room_name)
    texts = [f"push the no-such-block to ({xy[0]}, {xy[1]})",
             f"push the {room.objects[0].name} into the no-such-region",
             f"put the {room.objects[0].name} 5 m left of the {room.objects[0].name}"]
    if not inside(xy, room.surface):
        # A point off the surface is refused whatever else the clause says.
        texts.append(f"push the {room.objects[0].name} to ({xy[0]}, {xy[1]})")
    for text in texts:
        with pytest.raises(ValueError) as caught:
            parse_request(room_name, text)
        assert str(caught.value)


def test_blocked_and_contradictory_goals_are_rejected():
    """Goals no placement can satisfy are refused before any search starts."""
    kitchen = get_room("kitchen")
    (x0, y0, x1, y1), _ = kitchen.obstacles[0]
    blocked = [
        # Inside the kitchen fixture.
        f"push the red block to ({(x0 + x1) / 2:.4f}, {(y0 + y1) / 2:.4f})",
        # The same block asked to rest at two distant points.
        "push the red block to (0.90, -0.33) and push the red block to (1.25, 0.10)",
        # A gap longer than the surface diagonal, and one below the minimum.
        "separate the red block and the blue block by at least 2 m",
        "separate the red block and the blue block by at least 0.001 m",
        # Outside the certified workspace.
        "push the red block to (1.40, 0.20)",
        # A repeated object in a row.
        "line up the red, red and blue blocks along x spaced 0.10 m",
    ]
    for text in blocked:
        with pytest.raises(ValueError):
            parse_request("kitchen", text)
    # Left of itself is a repeated object.
    with pytest.raises(ValueError):
        parse_request("studio", "put the box 0.12 m left of the box")
    # Regions belong to their own room.
    with pytest.raises(ValueError):
        parse_request("kitchen", "push the red block into the bin")
    with pytest.raises(ValueError):
        parse_request("studio", "push the box into the bin")


def test_published_examples_parse_in_their_rooms():
    """Whatever examples are published today must parse in their own room; rooms without any are skipped."""
    published = {room: texts for room, texts in EXAMPLES.items() if texts}
    if not published:
        pytest.skip("no published examples yet")
    for room_name, examples in published.items():
        assert room_name in ROOM_NAMES, room_name
        for text in examples:
            assert parse_request(room_name, text), (room_name, text)


PAIR_ROOMS = [name for name in sorted(ROOMS) if len(ROOMS[name].objects) > 1]
TOL = 1e-9


def shifted(positions, dx, dy):
    return {name: (x + dx, y + dy) for name, (x, y) in positions.items()}


def same(result, other):
    """Two violation results agree: same verdict, shortfall equal to floating rounding."""
    return result[0] == other[0] and result[1] == pytest.approx(other[1], abs=TOL, rel=0.)


@settings(max_examples=60)
@given(st.sampled_from(PAIR_ROOMS), st.floats(-10, 10), st.floats(-10, 10), st.floats(.05, .3), st.floats(0, .2))
def test_separation_is_translation_invariant(room_name, dx, dy, gap, slack):
    """A satisfied separation stays satisfied by the same margin wherever the objects sit."""
    room = get_room(room_name)
    a, b = room.objects[0].name, room.objects[-1].name
    positions = {a: (.1, -.2), b: (.1 + gap + slack, -.2)}
    goal = [separate(a, b, gap)]
    ok, short = violations(room, goal, positions)
    assert ok and short <= TOL
    assert same(violations(room, goal, shifted(positions, dx, dy)), (ok, short))
    # Swapping the two names is the same predicate.
    assert same(violations(room, [separate(b, a, gap)], positions), (ok, short))


@settings(max_examples=60)
@given(st.sampled_from(PAIR_ROOMS), st.floats(-10, 10), st.floats(-10, 10), st.floats(.05, .3), st.floats(1e-4, .05))
def test_violated_separation_is_translation_invariant(room_name, dx, dy, gap, slack):
    """A separation that is short by some amount is short by the same amount after any shift."""
    room = get_room(room_name)
    a, b = room.objects[0].name, room.objects[-1].name
    positions = {a: (.1, -.2), b: (.1 + gap - slack, -.2)}
    goal = [separate(a, b, gap)]
    ok, short = violations(room, goal, positions)
    assert not ok and short == pytest.approx(slack, abs=TOL)
    assert same(violations(room, goal, shifted(positions, dx, dy)), (ok, short))


@settings(max_examples=60)
@given(st.sampled_from(PAIR_ROOMS), st.floats(-10, 10), st.floats(-10, 10), st.floats(.05, .3), st.floats(-.3, .3), st.floats(-.3, .3))
def test_left_of_depends_only_on_the_x_difference(room_name, dy, gx, gy, gap, change):
    """A left-of gap ignores y, is met at exactly the gap, and moves by any change in the x difference."""
    room = get_room(room_name)
    a, b = room.objects[0].name, room.objects[-1].name
    goal = [left_of(a, b, gap)]
    met = {a: (0., 0.), b: (gap, gy)}
    assert same(violations(room, goal, met), (True, 0.))
    # The y position of either object does not matter.
    assert violations(room, goal, {a: (0., 0.), b: (gap + gx, 9.)})[0] == (gx >= -TOL)
    other = {a: (0., dy), b: (gap + gx, gy + dy)}
    ok, short = violations(room, goal, other)
    # Shifting both objects in x leaves the x difference, so the result is unchanged.
    assert same(violations(room, goal, shifted(other, change, change)), (ok, short))
    assert short == pytest.approx(max(0., -gx), abs=TOL) and ok == (short <= 1e-9)
