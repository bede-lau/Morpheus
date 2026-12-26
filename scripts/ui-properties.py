"""Explore the interface at random and check the rules in docs/UI_RULES.md after every action.

python scripts/ui-properties.py --url http://127.0.0.1:5174 [--pages discover,train] [--seeds 1-3] [--steps 25]

Same idea as Bombadil (github.com/antithesishq/bombadil): random actions, rules that must hold in every state.
Reads (GET) reach the real workers when they run. Changes (POST) never do: a pretend worker answers them, so nothing heavy starts.
It also fails some requests on purpose. A failure prints its page and seed; run that page and seed again to repeat it.
"""
import argparse, asyncio, json, random, re, sys
from playwright.async_api import async_playwright, Error

PAGES={"home":"/","scan":"/?view=train&room=custom","builder":"/?view=builder","objects":"/?view=objects","demo":"/?view=demo","robots":"/?view=robots",
 "discover":"/?view=discover","train":"/?view=train&room=kitchen","so101":"/?view=train&robot=so101","vision":"/?view=vision","crossing":"/?view=crossing","compare":"/?view=workspace"}
JUNK=["","   ","Pick up the avocado","Move the avocado to the left","Open the cupboard","x"*500,"<img src=x onerror=window.__injected=1>","🥑"*60,"ارفع الكوب","-1","1e309","4294967296","0.5","W"*120,"'\"\\%00&room=studio"]
QUERIES=["","&room=nowhere","&run=zz","&run="+"f"*24,"&robot=%00","&task="+"%F0%9F%A5%91"*40,"&task=put+the+cup+on+the+book,+then+move+it+back","&crowd=up&detour=down","&scan=__proto__","&model=constructor"]
STORED=['{',"null","[1,null,{}]",'{"widthFraction":1e9,"right":-5,"bottom":null}','[{"id":"'+"a"*24+'","room":"kitchen","task":"'+"W"*400+'","status":"passed","passed":3,"total":3,"at":1}]']
SIZES=[(1440,900),(1024,700),(834,1112),(390,844),(320,640)]

# Everything the rules need to know about the page, read in one go.
READ=r"""()=>{
 const shown=e=>{const r=e.getBoundingClientRect(),s=getComputedStyle(e);return r.width>2&&r.height>2&&s.visibility!='hidden'&&!e.closest('[aria-hidden=true],.sr-only')&&e.checkVisibility()};
 const name=e=>(e.getAttribute('aria-label')||[...(e.labels||[])].map(l=>l.textContent).join(' ')||(e.getAttribute('aria-labelledby')||'').split(' ').map(i=>document.getElementById(i)?.textContent||'').join('')||e.textContent||e.title||[...e.querySelectorAll('img')].map(i=>i.alt).join('')).trim();
 const all=s=>[...document.querySelectorAll(s)].filter(shown), text=document.querySelector('main')?.innerText??'', ids=[...document.querySelectorAll('[id]')].map(e=>e.id);
 const foot=document.querySelector('.panel-foot'), f=foot&&foot.getBoundingClientRect();
 return {url:location.pathname+location.search,h1:document.querySelectorAll('h1').length,text,
  wide:document.documentElement.scrollWidth-innerWidth,
  unnamed:all('button,a[href],input:not([type=hidden]),textarea,select').filter(e=>!name(e)).map(e=>e.outerHTML.slice(0,110)),
  twice:[...new Set(ids.filter((x,i)=>ids.indexOf(x)!==i))],
  footPrimary:foot?[...foot.querySelectorAll('.primary')].filter(shown).length:0,
  footSeen:!f||f.height<3||!foot.querySelector('.primary')||f.bottom<=innerHeight+1,
  silent:[...document.querySelectorAll('.panel-foot .primary:disabled')].filter(shown).filter(b=>!/…$/.test(b.textContent.trim())&&!b.title&&!foot.querySelector('p,small')&&!document.querySelector('[role=alert]')&&!all('.stage-message').length).map(b=>b.textContent.trim()),
  views:/view=robots/.test(location.search)?0:[...document.querySelectorAll('.stage canvas,.feed canvas')].filter(shown).filter(c=>!/simulat/i.test((c.closest('.studio,.tour,main')??document.body).innerText)).length,
  range:[...document.querySelectorAll('progress,input[type=range]')].filter(e=>{const v=e.tagName=='PROGRESS'?+(e.getAttribute('value')??0):e.valueAsNumber,m=+(e.getAttribute('max')??(e.tagName=='PROGRESS'?1:100)),n=+(e.getAttribute('min')??0);return !(v>=n&&v<=m)&&m>=n}).map(e=>e.outerHTML.slice(0,110)),
  busy:all('.spin').length+(text.match(/Loading[^\n]*…|Starting the run|Opening the run|Capturing preview…|Stopping…/g)??[]).length,
  alerts:all('[role=alert]').map(e=>e.innerText.trim()), empty:all('[role=alert]').filter(e=>!e.innerText.trim()).length,
  final:/unseen starts/.test(document.querySelector('[aria-label="Discovery progress"]')?.innerText??''),verdict:document.querySelector('.discover-verdict')?.innerText??null, injected:!!window.__injected, canvases:document.querySelectorAll('canvas').length}}"""

def fake_run(r,body):
    """A finished run that respects the worker's contract, good or bad."""
    status=r.choice(["passed","failed"]); total=r.choice([0,3,3]); passed=total if status=="passed" else r.randint(0,max(0,total-1))
    if status=="passed": total=passed=3
    kind=r.choice([None,"push","manipulation","semantic-lift"]); frames=[{"time":i/4,"phase":"lift","progress":i/9,"geoms":[],"objects":[]} for i in range(r.choice([0,1,10]))]
    if status=="passed" and not frames: frames=[{"time":0,"phase":"lift","progress":1,"geoms":[],"objects":[]}]
    run={"room":body.get("room","kitchen"),"task":body.get("task",""),"status":status,"frames":frames,"goals":[],
      "progress":{"trial":r.choice([0,4,192]),"budget":192,"stage":"done","best":r.choice([None,.5]),"source":r.choice(["search","policy","reuse"])},
      "revalidation":{"passed":passed,"total":total}}
    if body.get("controller")=="steps":
        kind="steps"; end=r.choice(["failed","running"]) if status=="failed" and passed==0 else "verified"
        run.update(steps=[{"text":"Put the cup on the book","state":"verified","tries":r.choice([0,1,2])},{"text":"Move the "+r.choice(["cup","W"*120])+" back","state":end,"tries":1}],
          stop={"code":"target_lost","reason":"I lost sight of the object I was moving.","step":2} if end=="failed" else None,progress=dict(run["progress"],trial=2,budget=2))
    if kind: run["kind"]=kind
    if body.get("controller"): run["controller"]=body["controller"]
    if kind=="semantic-lift": run["camera_backdrop"]={"registered_kitchen":r.random()<.5}
    if status=="failed": run["error"]=r.choice(["Every trial missed the target.","The camera stopped. "+"W"*200]); run["failure_code"]=r.choice([None,"held_starts_failed"])
    if run.get("stop"): run["error"]=run["stop"]["reason"]
    if r.random()<.2: run["commanded_control_steps"]=0
    return run

class Session:
    def __init__(s,page,url,name,seed,cache): s.page,s.base,s.name,s.r,s.cache=page,url,name,random.Random(f"{name}-{seed}"),cache; s.trail,s.errors,s.runs,s.bad,s.posts,s.faults=[],[],{},{},[],True
    def fail(s,rule,detail): s.bad.setdefault(rule,(str(detail)[:260],list(s.trail[-6:])))

    async def answer(s,route):
        q,r=route.request,s.r; path=q.url[len(s.base):]
        try:
            poll=re.search(r"/discovery/[0-9a-f]{24}$",path)
            if s.faults and r.random()<(.25 if poll else .08):
                kind=r.choice(["drop","html","slow"]); s.trail.append(f"[{kind} {q.method} {path[:60]}]")
                if kind=="drop": return await route.abort()
                if kind=="html": return await route.fulfill(status=502,content_type="text/html",body="<h1>Bad gateway</h1>")
                await asyncio.sleep(.6)
            run=re.fullmatch(r"/api/training/discovery/([0-9a-f]{24})(/\w+)?",path)
            if run and run[1] in s.runs:
                job=s.runs[run[1]]
                if run[2]:
                    if run[2]=="/cancel": job["left"]=0; job["end"].update(status="failed",error="Stopped by the user.",revalidation={"passed":0,"total":0})
                    else: job["paused"]=run[2]=="/pause"
                    return await route.fulfill(json={"paused":job["paused"]})
                if not job["paused"]: job["left"]-=1
                if job["left"]>0:
                    live={**job["end"],"status":"refine","frames":[],"paused":job["paused"],"progress":{**job["end"]["progress"],"trial":3,"stage":"search"},"revalidation":{"passed":0,"total":0}}
                    for k in("error","failure_code","commanded_control_steps","camera_backdrop"): live.pop(k,None)
                    return await route.fulfill(json={"id":run[1],**live})
                return await route.fulfill(json={"id":run[1],**job["end"]})
            if q.method=="POST":
                body=q.post_data_json if "json" in q.headers.get("content-type","") else {}
                if path=="/api/training/discovery/steps": return await route.fulfill(json=r.choice([{"steps":[{"text":"Put the cup on the book","state":"pending","tries":0}]*r.randint(1,4),"message":None,"question":False},{"steps":[],"message":"Which object do you mean? Name it.","question":True}]))
                now=asyncio.get_event_loop().time()
                if path=="/api/training/discovery":
                    if s.posts: s.fail("R19 one press starts one run","a second start before the first was answered")
                    s.posts.append(now)
                if path=="/api/training/discovery" and r.random()<.8:
                    i="".join(r.choice("0123456789abcdef") for _ in range(24)); s.runs[i]={"left":r.randint(2,8),"paused":False,"end":fake_run(r,body)}
                    await asyncio.sleep(r.choice([0,.3])); return await route.fulfill(json={"id":i,"status":"refine"})
                return await route.fulfill(status=r.choice([400,409,503]),json={"error":r.choice(["Another job is running.","The request was not accepted."])})
            if path not in s.cache:
                got=await route.fetch(timeout=9000); s.cache[path]=(got.status,got.headers.get("content-type","application/json"),await got.body())
            status,kind,body=s.cache[path]; await route.fulfill(status=status,content_type=kind,body=body)
        except Error: pass
        finally:
            if q.method=="POST" and path=="/api/training/discovery": s.posts.clear()

    async def read(s):
        for _ in range(4):
            try:
                await s.page.wait_for_selector("h1",state="attached",timeout=6000); return await s.page.evaluate(READ)
            except Error as e:
                last=str(e)
                if "Timeout" in last: break
                await asyncio.sleep(.2)
        s.fail("R1 page always appears",last.split("\n")[0]); return None

    async def check(s):
        v=await s.read()
        if not v: return None
        if s.errors: s.fail("R2 no uncaught errors",s.errors[0])
        if v["h1"]!=1 or len(v["text"].strip())<20: s.fail("R1 page always appears",f"h1 {v['h1']}, {len(v['text'])} characters")
        clean=v["text"]
        for j in JUNK: clean=clean.replace(j,"") if len(j)>4 else clean
        for w in re.findall(r"\b(?:undefined|NaN|Infinity)\b|\[object \w+\]",clean): s.fail("R3 no raw values in text",f"{w} in …{clean[max(0,clean.find(w)-60):clean.find(w)+30]!r}")
        if v["wide"]>0: s.fail("R4 no sideways scrolling",f"{v['wide']} px at {s.page.viewport_size} {v['url'][:60]}")
        if v["unnamed"]: s.fail("R5 every control has a name",v["unnamed"][0])
        if v["twice"]: s.fail("R6 no repeated ids",v["twice"])
        if v["footPrimary"]>1: s.fail("R7 one main button",v["url"])
        if not v["footSeen"]: s.fail("R8 main button in sight",f"{s.page.viewport_size} {v['url'][:80]}")
        if v["silent"]:   # a short wait is fine, staying silent is not
            await s.page.wait_for_timeout(1500); again=await s.read(); v["silent"]=again and again["url"]==v["url"] and again["silent"]
        if v["silent"]: s.fail("R9 a blocked button says why",f"{v['silent']} {v['url'][:60]}")
        if v["views"]: s.fail("R10 simulated views are labelled",v["url"])
        if v["range"]: s.fail("R11 progress stays in range",v["range"][0])
        if v["empty"]: s.fail("R12 alerts say something",v["url"])
        if v["injected"]: s.fail("R13 typed text stays text",v["url"])
        if v["canvases"]>4: s.fail("R14 3D views are cleaned up",v["canvases"])
        m=re.search(r"run=([0-9a-f]{24})",v["url"])
        if m and m[1] in s.runs and v["verdict"] and v["final"]:
            end=s.runs[m[1]]; run=end["end"]; head=v["verdict"].split("\n")[0]
            if end["left"]<=0:
                if run["status"]=="failed" and re.match(r"Verified|Archived",head): s.fail("R15 a result is never softened",(head,run["status"]))
                if run["status"]=="failed" and run.get("error") and run["error"][:30] not in v["text"]: s.fail("R15 a result is never softened",("missing reason",run["error"][:60]))
                if run["status"]=="passed" and run.get("kind")=="semantic-lift" and run["room"]=="kitchen" and not run["camera_backdrop"]["registered_kitchen"] and "unverified" not in head: s.fail("R15 a result is never softened",("backdrop",head))
        return v

    async def act(s):
        p,r=s.page,s.r; kind=r.choices(["click","type","key","resize","reload","back","double","scroll","slide","main"],[44,12,8,4,2,3,6,4,5,12])[0]
        if kind=="main":
            box=await p.query_selector("#discovery-task:not(:disabled)")
            if box and not (await box.input_value()).strip(): s.trail.append("type a task"); await box.fill(r.choice(JUNK[2:5]))
            e=await p.query_selector(".panel-foot .primary:not(:disabled)")
            if e: s.trail.append(f"main {(await e.inner_text())[:30]!r}"); await (e.click if r.random()<.7 else e.dblclick)(timeout=1200,no_wait_after=True)
            return
        if kind in("click","double"):
            c=await p.query_selector_all("main button:not(:disabled),main summary,main a[href^='/'],main [role=option],[role=option],main input[type=checkbox],main input[type=radio],dialog button:not(:disabled)")
            c=[e for e in c if await e.is_visible()]
            if not c: return
            e=r.choice(c); label=" ".join((await e.get_attribute("aria-label") or await e.inner_text() or "?").split())[:40]; s.trail.append(f"{kind} {label!r}")
            await (e.click if kind=="click" else e.dblclick)(timeout=1200,no_wait_after=True)
        elif kind=="type":
            c=[e for e in await p.query_selector_all("main textarea:not(:disabled),main input:not(:disabled):not([type=range]):not([type=checkbox]):not([type=radio]):not([type=file])") if await e.is_visible()]
            if not c: return
            e,t=r.choice(c),r.choice(JUNK)
            if await e.get_attribute("type")=="number": t=r.choice(["","-1","0","7","0.5","4294967296","1e309"])
            s.trail.append(f"type {t[:24]!r}"); await e.fill(t,timeout=1200)
            if r.random()<.3: s.trail.append("Enter"); await p.keyboard.press("Enter")
        elif kind=="slide":
            c=[e for e in await p.query_selector_all("input[type=range]:not(:disabled)") if await e.is_visible()]
            if c: s.trail.append("slide"); e=r.choice(c); await e.focus(); await p.keyboard.press(r.choice(["Home","End","ArrowRight","PageDown"]))
        elif kind=="key": k=r.choice(["Tab","Escape","Enter","Shift+Tab","ArrowDown"," "]); s.trail.append(f"key {k!r}"); await p.keyboard.press(k)
        elif kind=="resize": w,h=r.choice(SIZES); s.trail.append(f"resize {w}x{h}"); await p.set_viewport_size({"width":w,"height":h})
        elif kind=="reload": s.trail.append("reload"); await p.reload(wait_until="commit")
        elif kind=="back" and not await p.evaluate("navigation.canGoBack"): return
        elif kind=="back": s.trail.append("back"); await p.go_back(wait_until="commit",timeout=3000)
        else: s.trail.append("scroll"); await p.mouse.wheel(0,r.choice([-600,900]))

    async def run(s,steps):
        p,r=s.page,s.r
        p.on("pageerror",lambda e:s.errors.append(str(e))); p.on("console",lambda m:s.errors.append(m.text) if m.type=="error" and "Failed to load resource" not in m.text else None)
        p.on("dialog",lambda d:asyncio.ensure_future(d.dismiss())); await p.route("**/api/**",s.answer)
        stored=r.choice(STORED)
        if r.random()<.4: s.trail.append(f"stored {stored[:30]}"); await p.add_init_script("if(!sessionStorage.seeded){sessionStorage.seeded=1;for(const k of ['morpheus-recent-runs','morpheus-pov-layout','morpheus-visitor-v1'])localStorage.setItem(k,%s)}"%json.dumps(stored))
        q=r.choice(QUERIES); path=PAGES[s.name]; path+=q if "?" in path else ("?"+q[1:] if q else ""); s.trail.append("open "+path[:70])
        await p.goto(s.base+path,wait_until="commit"); await p.wait_for_timeout(500); await s.check()
        for _ in range(steps):
            try: await s.act()
            except Error as e:
                if "Timeout" not in str(e) and "not attached" not in str(e) and "destroyed" not in str(e) and "closed" not in str(e): s.trail.append(f"(skipped: {str(e).splitlines()[0][:60]})")
            await p.wait_for_timeout(r.choice([30,120])); await s.check()
        # A run that finished on the worker is shown as finished, whatever was dropped on the way.
        # In the end everything settles: no spinner or "Loading" once the faults stop.
        s.faults=False
        for _ in range(16):
            v=await s.check()
            m=re.search(r"view=discover.*run=([0-9a-f]{24})",v["url"]) if v else None
            lost=bool(m and m[1] in s.runs and not s.runs[m[1]]["paused"] and not v["final"])
            if not v or not (v["busy"] or lost): break
            await p.wait_for_timeout(500)
        else: s.fail("R18 a dropped connection does not lose a run" if lost else "R16 work always finishes",(v["url"][:80],[l for l in v["text"].split("\n") if "…" in l][:3],v["alerts"][:2]))
        return s

async def main():
    a=argparse.ArgumentParser(); a.add_argument("--url",required=True); a.add_argument("--pages",default=",".join(PAGES)); a.add_argument("--seeds",default="1"); a.add_argument("--steps",type=int,default=20); a.add_argument("--parallel",type=int,default=4); a.add_argument("--channel",help="use an installed browser, for example chrome"); o=a.parse_args()
    lo,_,hi=o.seeds.partition("-"); seeds=range(int(lo),int(hi or lo)+1); gate,cache,found,done,runs,ended=asyncio.Semaphore(o.parallel),{},{},0,0,0
    async with async_playwright() as p:
        b=await p.chromium.launch(channel=o.channel,args=["--use-angle=metal"] if sys.platform=="darwin" else ["--enable-unsafe-swiftshader"])
        async def one(name,seed):
            nonlocal done,runs,ended
            async with gate:
                w,h=random.Random(seed).choice(SIZES[:4]); c=await b.new_context(viewport={"width":w,"height":h}); s=Session(await c.new_page(),o.url.rstrip("/"),name,seed,cache)
                try: await asyncio.wait_for(s.run(o.steps),75)
                except asyncio.TimeoutError: s.fail("R17 the page keeps responding","no answer in 75 s")
                except Error as e: s.fail("R17 the page keeps responding",str(e).splitlines()[0])
                await c.close(); done+=len(s.trail); runs+=len(s.runs); ended+=sum(j["left"]<=0 for j in s.runs.values())
                for rule,(d,t) in s.bad.items(): found.setdefault(rule,[]).append((name,seed,d,t))
        await asyncio.gather(*(one(n,s) for s in seeds for n in o.pages.split(","))); await b.close()
    for rule in sorted(found,key=lambda x:int(re.search(r"\d+",x)[0])):
        print(f"\nFAIL {rule} ({len(found[rule])})")
        for name,seed,d,t in found[rule][:4]: print(f"  {name} seed {seed}: {d}\n    after: {' > '.join(t)}")
    print(f"\n{done} actions and faults, {runs} pretend runs started, {ended} finished, {len(o.pages.split(','))} pages, seeds {o.seeds}: {'all rules held' if not found else str(len(found))+' rules broken'}"); sys.exit(bool(found))
asyncio.run(main())
