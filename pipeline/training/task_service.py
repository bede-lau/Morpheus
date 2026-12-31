"""Multi-step requests in Discover: show the plan, run it, repeat it from three unseen starts, and only then save it."""
from . import semantic_scene, task_demo_room, task_plan, task_sequence
from .kitchen_manipulation_physics import STATIONS
from .task_world import SimulatedWorld

LIBRARY_NAME = "task-sequences.json"
SECONDS = 420.              # a first run and three unseen starts, on a busy computer
EXAMPLES = ("Put the cup beside the water bottle, then move the water bottle back",)
STARTS = 3
FIRST_START = 907           # the same unseen starts that single moves are checked from


def composed(text):
    """Recognize valid sequences before routing them through a single-action parser."""
    try:
        return len(task_plan.parse(text).steps) > 1
    except task_plan.Unresolved:
        return False


def preview(text):
    """The steps as the robot reads them, or its question. Nothing is looked at and nothing moves."""
    try:
        plan = task_plan.parse(text)
    except task_plan.Unresolved as exc:
        return dict(steps=[],code=exc.code,question=isinstance(exc,task_plan.Clarify),message=str(exc))
    return dict(steps=[dict(text=task_plan.describe(s),state="pending",tries=0) for s in plan.steps],code=None,question=False,message=None)


def new_run(text, *, seed, layout, props, prop_revision, station):
    """The fields of a Discover run for this request, or ValueError in words a person can act on."""
    plan = preview(text)
    if plan["code"]:
        raise ValueError(plan["message"])
    station = station or "kitchen"
    if station not in STATIONS:
        raise ValueError("Unknown work station.")
    run = dict(kind="steps",controller="steps",goals=[],steps=plan["steps"],stop=None,seed=seed,layout=layout or "tabletop",station=station,
               progress=dict(stage="look",trial=0,budget=len(plan["steps"]),best=None,segments=None),
               revalidation=dict(passed=0,total=STARTS,as_is=0,replanned=0,cases=[]))
    if props is not None:
        run["props"] = list(props)
    if prop_revision is not None:
        run["prop_revision"] = prop_revision
    return run


def _public(record):
    texts = [task_plan.describe(s) for s in task_plan.validate(record["plan"],record["text"]).steps]
    return [dict(text=text,state=s["state"],tries=s["tries"],**({"how":s["how"]} if s.get("how") else {})) for text,s in zip(texts,record["steps"])]


def execute(run, result, *, storage, check, publish, world=SimulatedWorld, place=None, library=None,
            stale=lambda:False, begin_save=None):
    """Fill ``result``. ``publish`` shows changes to the run while it goes on. ``place`` is a room that somebody measured:
    it brings its own objects and starts, and its saved steps are in a ``library`` of their own."""
    library = library or storage/LIBRARY_NAME
    seed,layout,station = run["seed"],run["layout"],run["station"]
    revision = {k:run[k] for k in ("prop_revision",) if k in run}
    items = (semantic_scene.scene(seed,categories=run.get("props"),layout=layout,**revision) if place is None
             else place.variation(seed if (run["room"] == task_demo_room.NAME or getattr(place,"primitive_sequence",False)) and seed else None)["semantic_objects"])
    revisions = semantic_scene.revisions(items)
    names = tuple(o["asset"] if "local_mesh" in o else o["category"] for o in items)
    if revisions:
        result["prop_revisions"] = revisions

    def attempt(objects, label, saved, *, shown):
        def step(now, phase):
            if shown:
                publish(progress=dict(run["progress"],stage="policy",phase=phase,trial=now.id))
        room = world(objects,station=place or station,check=check,progress=step,record=shown)
        if shown and place is not None and hasattr(room, "on_frame"):
            from .room_manipulation import replay
            # Keep only the latest pose in polling responses. Archive the whole nominal run at the end.
            room.on_frame = lambda frame: publish(frames=replay([frame], place, place.area))
        saved = task_sequence.load_skill(library,run["task"],room) if saved is None else saved
        room.memory = {} if saved is None else saved["memory"]
        task = task_sequence.start(run["task"],room,storage/"tasks"/f'{run["id"]}-{label}.json',
                                   plan=saved.get("plan") if saved else None)
        if shown:
            task.listen = lambda record:publish(steps=_public(record))
            publish(steps=_public(task.record))
        try:
            final = task.go(check=check)
        except OSError:
            # A checkpoint can fail after motion, before go returns a record.
            # Keep the nominal observations while the caller reports the error.
            if shown and room.commands:
                result.update(frames=room.frames, commanded_control_steps=room.commands)
            raise
        truth = room.grader.finished(task.plan,room.data)
        return room,saved,final,final["status"]=="done" and all(truth)

    room,saved,first,success = attempt(items,"first",None,shown=True)
    backdrop = room.backdrop()
    result["matched_by"] = dict(getattr(room,"matched",{}))          # name -> "name" or "picture"
    result.update(steps=_public(first),stop=first["stop"],frames=room.frames if first["commands"] else [],source="vision_policy" if saved is None else "saved_policy",
                  commanded_control_steps=first["commands"],replans=first["replans"],camera_backdrop=backdrop,
                  failure_code=(first["stop"] or {}).get("code"))
    if (first["stop"] or {}).get("code") in ("blind","stale_observation","invalid_observation"):
        result["perception"] = dict(run["perception"],blind=True,blind_reason=first["stop"]["reason"])
    if not success:
        result["error"] = (first["stop"] or {}).get("reason") or "The final check in simulation did not confirm every step."
        return
    if station=="kitchen" and not backdrop["registered_kitchen"]:
        result.update(failure_code="camera_backdrop_"+backdrop["status"],error=backdrop["reason"])
        return
    # The nominal motion is complete. Let the user watch it while new starts run.
    replay = room.frames
    if place is not None:
        from .room_manipulation import replay as in_room
        replay = in_room(replay, place, place.area)
    publish(progress=dict(run["progress"],stage="revalidate"),frames=replay)
    cases,held = [],[]
    memory = saved["memory"] if saved is not None else room.learned
    for pose in [p for p in range(FIRST_START,FIRST_START+STARTS+1) if p!=seed][:STARTS]:
        if not check():
            return  # Discover reports the deadline or cancellation.
        objects = (semantic_scene.scene(pose,categories=names,layout=layout,**({"prop_revision":revisions} if revisions else {}))
                   if place is None else place.variation(pose)["semantic_objects"])
        _,_,final,ok = attempt(objects,f"start-{pose}",dict(memory=memory,plan=first["plan"]),shown=False)
        if final["status"] == "interrupted":
            return  # An unfinished start supplies no result to the verifier.
        stop = final["stop"] or {}
        held.append(final)
        cases.append(dict(pose_seed=pose,success=ok,mode="frozen" if ok else None,failure_code=stop.get("code"),
                          reason=(f'Step {stop["step"]}: ' if stop.get("step") else "")+(stop.get("reason") or "") or None))
        passed = sum(c["success"] for c in cases)
        result["revalidation"] = dict(passed=passed,total=STARTS,as_is=passed,replanned=0,cases=cases)
        publish(revalidation=result["revalidation"])
        if stop.get("code") in task_sequence.NEVER_RESUMED:
            break                   # an unsafe start ends the check
    if len(cases)<STARTS or not all(c["success"] for c in cases):
        result.update(failure_code="held_starts_failed",error="The steps worked here, but not from every unseen start. Nothing was saved.")
        return
    if not check() or stale():
        return                      # the caller reports it; nothing learned in an old room may be saved
    if saved is None:
        if begin_save is not None and not begin_save():
            return
        task_sequence.save_skill(library,first,held,memory=memory)
    result.update(status="passed",error=None)
