"""Offline property checks, native dynamics and isolated service recovery tests."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import urllib.error

import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("aiohttp")
pytest.importorskip("hypothesis")
from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from hypothesis import given, strategies as st
from pipeline.training import agents, server
from pipeline.training.health import Fault, LIMITS, Monitor
from pipeline.training.physics import ASSETS, World
from pipeline.training.plan import ACTIONS, EXAMPLES, validate, verify_request
from pipeline.training.trial import Trial, evaluate, stable
from pipeline.training.learning import train

native = pytest.mark.skipif(not (ASSETS/"go2/policy.onnx").exists(),reason="Prepare simulation assets")
PLANS = {"stretch":["push6","wait1","push12","wait1","push18"],
         "go2":["approach","home"]*3, "g1":["halfway","wait1","approach","halfway","approach"]}


def program(robot):
    arm = robot == "stretch"
    return agents.compile_program(dict(scene="scene(.56,.6,.05)" if arm else "scene(1.55,.6,.05)",
        reward="reward(6,-.2,-.02,.3)", policy="ppo(32,6,.0003)"), arm)


@given(st.sampled_from(list(PLANS)),st.lists(st.sampled_from(ACTIONS+("wait0","push7","turn")),max_size=15))
def test_generated_plans(robot, steps):
    moves = [s for s in steps if not s.startswith("wait")]
    valid = (1 <= len(steps) <= 12 and steps[0] in moves and "wait0" not in steps and
             (moves == [s for s in ("push6","push12","push18") if s in moves] if robot=="stretch"
              else moves[0]!="home" and set(moves)<={"home","approach","halfway"}
              and all(a!=b for a,b in zip(moves,moves[1:]))))
    if valid:
        assert validate(robot,"bowl",steps)==tuple(steps)
    else:
        with pytest.raises(ValueError):
            validate(robot,"bowl",steps)


@given(st.integers(1,50),st.integers(1,6))
def test_repetitions_preserved(requested,planned):
    steps = ["approach","home"]*planned
    text = f"Visit the bowl for {requested} round trips."
    if requested==planned:
        verify_request(text,"go2","bowl",steps)
    else:
        with pytest.raises(ValueError):
            verify_request(text,"go2","bowl",steps)


@given(st.integers(0,10000),st.sampled_from(["slow down","pause","nudge","go faster"]))
def test_numeric_changes_are_never_stripped(n,change):
    with pytest.raises(ValueError):
        server.interpret(f"{change} {n}%","go2")


@given(st.floats(.08,.14,allow_nan=False),st.integers(1,23))
def test_unstable_motion_cannot_pass(amplitude,index):
    samples=np.zeros((25,2))
    samples[index,0]=amplitude
    assert not stable(samples,False) and not stable(samples,True)


@given(st.sampled_from(list(PLANS)),st.floats(allow_nan=True,allow_infinity=True))
def test_temperature_boundary_and_latch(robot,t):
    m=Monitor(robot)
    channel=next(iter(m.limits))
    sample=m.simulated(0.)
    sample.temperatures[channel]=t
    if -40 <= t < m.limits[channel]:
        m.check(sample,0.)
    else:
        with pytest.raises(Fault):
            m.check(sample,0.)
        with pytest.raises(Fault):
            m.check(m.simulated(.02),.02)


@given(st.sampled_from(list(PLANS)),st.integers(1,4000),st.integers(-100,0))
def test_stale_or_replayed_packets(robot,seq,delta):
    m=Monitor(robot)
    m.check(replace(m.simulated(0.),sequence=seq),0.)
    with pytest.raises(Fault):
        m.check(replace(m.simulated(.02),sequence=seq+delta),.02)


@pytest.mark.parametrize("request_text",[
    "1) visit the bowl, 2) return, 3) walk to the mug, 4) wait, 5) visit the bowl, 6) return.",
    "1) visit the bowl, 2) return, 3) visit the bowl, 4) return.",
    "Visit the bowl, lift it, then return.", "Push the bowl and return.",
    "Make three complete trips to the bowl. Do not stop after one round trip."])
def test_refuse_dropped_actions(request_text):
    with pytest.raises(ValueError):
        verify_request(request_text,"go2","bowl",["approach","home"])


def test_critic_rejects_omissions_before_specialists(monkeypatch):
    a=agents.Agents(lambda _:None,lambda:None)
    monkeypatch.setattr(a,"ask",lambda *args:dict(coverage="reject",reason="missing final wait"))
    with pytest.raises(agents.IncompletePlan,match="missing final wait"):
        a.design(dict(request="Approach the bowl and wait",robot="go2",steps=["approach"]))


@pytest.fixture(scope="module",params=list(PLANS))
def trained(request):
    torch.set_num_threads(1)
    robot=request.param
    p=program(robot)
    actor=train(robot,p,7,lambda _:None,lambda:None,steps=PLANS[robot])
    return World(robot,"mug" if robot=="g1" else "bowl",p.friction),actor,p


@native
def test_native_order_and_recovery(trained):
    w,actor,p=trained
    steps=PLANS[w.robot]
    for i,condition in enumerate(["clean","physical","text","combined"]):
        row=evaluate(w,actor,p,steps,180981+i,condition)
        assert server.verified(row,steps,condition),row
        assert not server.verified(dict(row,completed=row["completed"][:-1]),steps,condition)
        for key,value in [("time",float("inf")),("hold",0),("actual",[4,4]),("error",float("nan")),
                          ("contact",w.robot!="stretch"),("action","skip")]:
            bad=[dict(row["completed"][0],**{key:value}),*row["completed"][1:]]
            assert not server.verified(dict(row,completed=bad),steps,condition)
        assert [r["cause"] for r in row["replans"]]==row["interventions"]


@native
def test_injected_faults_stop_motion_and_require_fresh_trial(trained):
    w,actor,p=trained
    cases = dict(missing=lambda s:None, crash=lambda s:1/0,
        stale=lambda s:replace(s,sent=s.sent-.2), future=lambda s:replace(s,sent=s.sent+.02),
        replay=lambda s:replace(s,sequence=s.sequence-1), reboot=lambda s:replace(s,boot=2),
        crc=lambda s:replace(s,crc_ok=False), runstop=lambda s:replace(s,runstop=True),
        power=lambda s:replace(s,voltage_ok=False), controller=lambda s:replace(s,controller_ok=False),
        channel=lambda s:replace(s,temperatures={}), bad_number=lambda s:replace(s,sent=float("nan")))
    for channel,limit in LIMITS[w.robot].items():
        cases[channel]=lambda s,c=channel,l=limit:replace(s,temperatures={**s.temperatures,c:l})
    for name,inject in cases.items():
        t=Trial(w,actor,p,PLANS[w.robot],234)
        for _ in range(65):
            t.tick()
        t.change("nudge")
        t.tick()
        previous=w.d.qpos.copy()
        now=w.d.time
        t.read_sample=lambda at:inject(t.monitor.simulated(at))
        t.tick()
        assert t.status=="fault" and not t.completed,(name,t.report())
        t.read_sample=t.monitor.simulated
        t.tick()
        assert w.d.time==now and np.array_equal(w.d.qpos,previous)
        assert not w.d.ctrl.any() and not w.d.xfrc_applied.any() and not w.command.any() and not w.impulse
        with pytest.raises(ValueError):
            t.change("normal")
    fresh=Trial(w,actor,p,PLANS[w.robot],235)
    fresh.tick()
    assert fresh.status=="running" and fresh.monitor.fault is None


@native
def test_policy_failure_and_nan_telemetry(trained):
    w,actor,p=trained
    for failure in ("nan","policy","crash"):
        t=Trial(w,actor,p,PLANS[w.robot],201)
        if failure=="nan":
            w.d.qpos[0]=float("nan")
        else:
            t.actor=lambda x:torch.tensor([float("inf")]) if failure=="policy" else 1/0
        t.tick()
        assert t.status=="fault" and not w.d.ctrl.any()
        json.dumps(t.frame(),allow_nan=False)


@native
def test_feedback_from_actual_failed_transition(tmp_path,monkeypatch):
    monkeypatch.setattr(server,"RUNS",tmp_path)
    torch.set_num_threads(1)
    j=server.Job("stretch",EXAMPLES["stretch"])
    monkeypatch.setattr(j.agents,"facilitate",lambda *_:dict(task="plan",message="slide",object="bowl",steps=PLANS["stretch"]))
    monkeypatch.setattr(j.agents,"design",lambda *_:program("stretch"))
    original=server.evaluate
    def force_stall(w,actor,*args):
        if not j.results and not j.attempts:
            actor=torch.nn.Sequential(torch.nn.Linear(3,1),torch.nn.ReLU())
            for param in actor.parameters():
                param.data.zero_()
        return original(w,actor,*args)
    monkeypatch.setattr(server,"evaluate",force_stall)
    j.run(j.train)
    assert j.qualified and len(j.attempts)==2,j.logs
    failed=j.attempts[0]["results"][0]
    assert failed["status"]=="failed" and failed["observation"] and "timed out" in failed["reason"]
    assert any("failed transitions with 512" in e["message"] for e in j.logs)
    assert {r["seed"] for r in j.results}.isdisjoint(r["seed"] for r in j.attempts[0]["results"])


def test_http_boundaries(tmp_path,monkeypatch):
    monkeypatch.setattr(server,"RUNS",tmp_path)
    monkeypatch.setattr(agents.Agents,"facilitate",lambda *_:dict(task="refine",message="clarify"))
    async def run():
        async with TestClient(TestServer(server.app())) as client:
            for s in ["","   ","a"*4097,"\ud800",None,True]:
                assert (await client.post(server.PREFIX,json=dict(robot="go2",task=s))).status==400
            assert (await client.post(server.PREFIX,json={},headers={"Origin":"https://external.example"})).status==403
            assert (await client.post(server.PREFIX,data="test")).status==415
            for n in [299,300,301,424,4096]:
                prompt=" 👋"+"x"*(n-3)+" "
                r=await client.post(server.PREFIX,json=dict(robot="go2",task=prompt))
                assert r.status==202
                data=await r.json()
                while data["active"]:
                    await asyncio.sleep(.01)
                    data=await (await client.get(server.PREFIX+"/"+data["id"])).json()
                assert data["request"]==prompt and data["status"]=="refine"
    asyncio.run(run())


@native
def test_live_api_disconnect_rearm_cancel_and_partial(tmp_path,monkeypatch):
    monkeypatch.setattr(server,"RUNS",tmp_path)
    monkeypatch.setattr(server,"LINK_TIMEOUT",.35)
    torch.set_num_threads(1)
    monkeypatch.setattr(agents.Agents,"facilitate",lambda *_:dict(task="plan",steps=["push6"],object="bowl",message="slide"))
    monkeypatch.setattr(agents.Agents,"design",lambda *_:program("stretch"))
    async def run():
        async with TestClient(TestServer(server.app())) as client:
            created=await (await client.post(server.PREFIX,json=dict(robot="stretch",task="Slide the bowl 6 cm"))).json()
            url=server.PREFIX+"/"+created["id"]
            async def until(status,nonce=None):
                for _ in range(1200):
                    data=await (await client.get(url,headers={"X-Morpheus-Run":nonce or ""})).json()
                    if data["status"]==status and (data["active"]==(status in ["paused","running"])):
                        return data
                    await asyncio.sleep(.025)
                pytest.fail(str(data["logs"][-3:]))
            async def send(text,nonce=None,expected=200):
                r=await client.post(url,json=dict(text=text,liveId=nonce))
                assert r.status==expected,await r.text()
                return await r.json()
            await until("ready")
            first=(await send("start"))["liveId"]
            await until("running",first)
            await send("pause",first)
            await send("resume","stale",400)
            await until("fault","stale")
            await send("resume",first,400)
            await send("start",None,400)
            second=(await send("start",first))["liveId"]
            assert second!=first
            await until("running",second)
            await send("pause",second)
            await send("cancel",first,400)
            await send("slow down 90%",second,400)
            await send("stop farther away",second,400)
            await send("nudge",second)
            await send("resume",second)
            done=await until("partial",second)
            assert len(done["rejected"])==2 and done["frame"]["completed"]
            third=(await send("start",second))["liveId"]
            await until("running",third)
            await send("cancel",third)
            await until("cancelled",third)
            await send("start",third,400)
            saved=json.loads((tmp_path/created["id"]/"report.json").read_text())
            assert [row["outcome"] for row in saved["live"]]==["fault","partial","cancelled"]
    asyncio.run(run())


@native
def test_killed_worker_reopens_as_read_only(tmp_path):
    # This process has no OpenAI key, shares no run directory with the workbench
    # and binds a kernel-assigned loopback port. Kill it during native playback.
    import os
    command="""
import sys,asyncio,torch
from pathlib import Path
from aiohttp import web
from pipeline.training import server,agents
server.RUNS=Path(sys.argv[1])
torch.set_num_threads(1)
agents.Agents.facilitate=lambda *_:dict(task="plan",steps=["push6","wait5","push18"],object="bowl",message="slide")
agents.Agents.design=lambda *_:agents.compile_program(dict(scene="scene(.56,.6,.05)",reward="reward(6,-.2,-.02,.3)",policy="ppo(32,6,.0003)"),True)
async def serve():
    runner=web.AppRunner(server.app())
    await runner.setup()
    site=web.TCPSite(runner,"127.0.0.1",0)
    await site.start()
    print(runner.addresses[0][1],flush=True)
    await asyncio.Event().wait()
asyncio.run(serve())
"""
    def launch():
        proc=subprocess.Popen([sys.executable,"-u","-c",command,str(tmp_path)],stdout=subprocess.PIPE,
            text=True,env={k:v for k,v in os.environ.items() if k!="OPENAI_API_KEY"})
        return proc,"http://127.0.0.1:"+proc.stdout.readline().strip()+server.PREFIX
    def request(path,body=None,nonce=""):
        req=urllib.request.Request(base+path,data=json.dumps(body).encode() if body else None,
            headers={"Content-Type":"application/json","X-Morpheus-Run":nonce})
        with urllib.request.urlopen(req,timeout=5) as r:
            return json.load(r)
    proc,base=launch()
    try:
        path="/"+request("",dict(robot="stretch",task="slide, wait, slide"))["id"]
        deadline=time.monotonic()+45
        while request(path)["active"]:
            assert time.monotonic()<deadline
            time.sleep(.05)
        nonce=request(path,dict(text="start"))["liveId"]
        while not (request(path,nonce=nonce)["frame"] or {}).get("completed"):
            assert time.monotonic()<deadline
            time.sleep(.05)
        proc.kill()
        proc.wait(timeout=10)
        proc,base=launch()
        recovered=request(path)
        assert recovered["archived"] and recovered["status"]=="interrupted"
        assert not recovered["active"] and not recovered["qualified"]
        assert len(recovered["frame"]["completed"])==1
        assert request(path)["status"]=="interrupted"
        with pytest.raises(urllib.error.HTTPError) as e:
            request(path,dict(text="resume",liveId=nonce))
        assert e.value.code==404
    finally:
        proc.kill()
        proc.wait(timeout=10)



@native
@pytest.mark.parametrize("direction",[-1,1])
def test_g1_three_rapid_nudges(direction):
    torch.set_num_threads(1)
    p=program("g1")
    actor=train("g1",p,7,lambda _:None,lambda:None)
    t=Trial(World("g1","bowl",p.friction),actor,p,"approach",432210)
    interventions={51:"nudge",58:"nudge",65:"nudge",80:"slower",100:"farther",145:"normal"}
    for tick in range(1100):
        if tick in interventions:
            t.change(interventions[tick],direction)
        t.tick()
        if t.status!="running":
            break
    assert t.status=="passed" and t.edits==list(interventions.values()),t.report()


def test_report_write_failure_revokes_success(tmp_path,monkeypatch):
    monkeypatch.setattr(server,"RUNS",tmp_path)
    j=server.Job("g1","approach the bowl")
    def fail():
        raise OSError("disk full")
    monkeypatch.setattr(j,"save",fail)
    j.qualified=True
    j.run(lambda:None)
    assert not j.active and not j.qualified and j.status=="failed"


@native
def test_moved_target_replans_and_out_of_bounds_stops():
    torch.set_num_threads(1)
    p=program("go2")
    steps=["approach","wait1","home","approach","home"]
    actor=train("go2",p,7,lambda _:None,lambda:None,steps=steps)
    w=World("go2","mug",p.friction)
    t=Trial(w,actor,p,steps,78003)
    for _ in range(90):
        t.tick()
    old=t.goal.copy()
    w.obj[0]+=.09
    t.tick()
    assert t.replans[-1]["cause"]=="object moved" and t.goal[0]>old[0]+.08
    declined=[]
    while t.status=="running":
        if t.action in ("wait1","home") and t.action not in declined:
            before=t.goal.copy()
            with pytest.raises(ValueError):
                t.change("farther")
            assert np.array_equal(t.goal,before)
            declined.append(t.action)
        t.tick()
    assert t.status=="passed" and declined==["wait1","home"] and not t.edits
    t=Trial(w,actor,p,steps,78004)
    w.obj[1]=.42
    t.tick()
    assert t.status=="failed" and "corridor" in t.reason and not w.d.ctrl.any()


@given(st.integers(0,9999),st.sampled_from(["__import__","print","open","eval","abs"]))
def test_nested_generated_code_is_rejected(value,name):
    with pytest.raises(ValueError):
        agents.compile_program(dict(scene="scene(.56,.6,.05)",reward="reward(6,-.2,-.02,.3)",
                                   policy=f"ppo(32,6,{name}({value}))"),True)


def test_explicit_wrong_robot_and_amounts():
    for text,robot in [("push the bowl farther","go2"),("stop farther away","stretch"),
                       ("slow down 90%","g1"),("don't pause","go2"),("slow down then resume","g1")]:
        with pytest.raises(ValueError):
            server.interpret(text,robot)
