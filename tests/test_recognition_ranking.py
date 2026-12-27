"""The calibrated selector: which proposal it picks, when it refuses, and what it tells the person."""
from types import SimpleNamespace
import numpy as np
import pytest

from pipeline.training import semantic_model, semantic_perception as perception, semantic_ranking as ranking
from pipeline.training.vision_perception import Estimate

CAMERA = dict(width=160,height=120,fx=200.,fy=200.,cx=79.5,cy=59.5,pixel_scale=4.,
              T_mount_camera=np.eye(4).ravel().tolist())


def candidate(ys, xs, depth, at=(0.,0.,0.)):
    z = depth[ys,xs]
    points = np.stack(((xs-CAMERA["cx"])*z/CAMERA["fx"],(ys-CAMERA["cy"])*z/CAMERA["fy"],z),axis=1)
    crop = np.zeros((8,8,3),np.uint8)
    return perception.Candidate(Estimate(perception.LABEL,pos_base=at,extent=(.05,.05,.05),visible_px=len(ys),
                                         confidence=1.,state="tracked"),crop,(crop,),None,(points,0.))


def scene(count):
    """Square proposals in a row, far enough apart to isolate."""
    depth,found = np.full((120,160),.8),[]
    for i in range(count):
        ys,xs = (v.ravel() for v in np.mgrid[40:60,10+45*i:30+45*i])
        depth[ys,xs] = .7
        found.append(candidate(ys,xs,depth,(.6,-.2+.2*i,.03)))
    return np.full((120,160,3),120,np.uint8),depth,found


class Model(semantic_model.Siglip):
    """SigLIP2 with embeddings chosen by the test. ``matches`` gives each proposal's similarity to named things in the
    first picture; ``closer`` the same for the finer one, when it shows more."""
    def __init__(self, query, matches, closer=None):
        self.query,self.matches,self.closer = query,matches,closer or matches
        fitted = ranking.calibration()
        names = ranking.rivals()
        request = np.random.default_rng(0).normal(size=768)
        request -= fitted["rivals"].T@np.linalg.lstsq(fitted["rivals"].T,request,rcond=.3)[0]
        self.request = request/np.linalg.norm(request)
        self.basis = np.vstack((self.request,fitted["rivals"]))
        self.names = ("request",*names)
        # The step ``adjust`` applies, undone, so the shipped fit is what decides.
        self.undo = [np.linalg.inv((np.eye(768)-fitted["damping"+v].T@fitted["damping"+v])
                                   @(np.eye(768)+fitted["head_in"+v].T@fitted["head_out"+v])) for v in ("","_alone")]
        self.centres = [fitted["centre"],fitted["centre_alone"]]

    def vector(self, match):
        """The smallest vector near the wanted similarities: exact for the named things, small for all others."""
        named = [i for i,n in enumerate(self.names) if n in match]
        weight = np.where(np.isin(np.arange(len(self.names)),named),100.,1.)
        wanted = np.array([match.get(n,0.) for n in self.names])/100.
        return np.linalg.lstsq(self.basis*weight[:,None],wanted*weight,rcond=None)[0]

    def crops(self, matches):
        return [centre+self.vector(m)@undo for m in matches for centre,undo in zip(self.centres,self.undo)]

    def describe(self, label, templates):
        return self.request if label==self.query else np.zeros_like(self.request)

    def embed(self, crops):
        if len(crops)==2*len(self.matches):
            return np.array(self.crops(self.matches))
        assert len(crops)==4*len(self.closer)
        return np.array([v for m in self.closer for v in (*self.crops([m]),*self.crops([m]))])

    def looks(self):
        """The adjusted vectors ``decide`` reads: in context, and alone."""
        fitted,vectors = ranking.calibration(),np.array(self.crops(self.matches))
        return ranking.adjust(vectors[::2],fitted),ranking.adjust(vectors[1::2],fitted,"_alone")


def finer(rgb, depth):
    return (np.kron(rgb,np.ones((2,2,1),np.uint8)),np.kron(depth,np.ones((2,2))),
            dict(CAMERA,width=320,height=240,fx=400.,fy=400.,cx=159.5,cy=119.5,pixel_scale=8.))


def choose(query, matches, closer=None):
    rgb,depth,found = scene(len(matches))
    model = Model(query,matches,closer)
    picked,evidence = ranking.select(found,query,rgb,depth,CAMERA,model,closer=finer(rgb,depth))
    return (None if picked is None else found.index(picked)),evidence


def test_a_clear_match_is_picked_and_a_better_rival_name_refuses_it():
    assert choose("teapot",[{"request":1.,"apple":7.},{"request":8.,"lamp":3.}])[0]==1
    index,evidence = choose("hammer",[{"request":5.,"axe":8.}])
    assert index is None and evidence["status"]=="absent" and evidence["nearest_name"]=="axe"


def test_a_weak_match_is_refused_even_when_no_rival_name_fits():
    index,evidence = choose("teapot",[{"request":.5}])
    assert index is None and evidence["status"]=="absent"


@pytest.mark.parametrize("second",[8.,6.])
def test_two_objects_that_both_match_are_not_guessed_between(second):
    index,evidence = choose("candle",[{"request":8.},{"request":second}])
    assert index is None and evidence["status"]=="ambiguous" and evidence["copies"]==1


def test_a_copy_that_looks_the_same_counts_even_with_a_low_score_but_a_speck_does_not():
    pixels = np.array([400,300,300])
    margins = np.array([2.,-9.,-9.])
    assert ranking.copies(0,margins,np.array([1.,.6,.1]),pixels).tolist()==[1]
    assert ranking.copies(0,margins,np.array([1.,.2,.1]),pixels).tolist()==[]
    assert ranking.copies(0,np.array([2.,-.5,-9.]),np.array([1.,0.,0.]),pixels).tolist()==[1]
    assert ranking.copies(0,np.array([2.,1.,-9.]),np.array([1.,.9,.1]),np.array([400,20,300])).tolist()==[]


def test_a_neighbour_that_another_name_explains_better_is_not_a_second_copy():
    """A plain lemon also resembles an avocado a little. It must not block a clear avocado."""
    index,evidence = choose("avocado",[{"request":9.},{"request":5.5,"lemon":10.}])
    assert index==0 and evidence["copies"]==0


def test_a_foreground_patch_cannot_be_its_own_occluder():
    # The nearer object's curved edge is between two depth samples. There
    # is no third surface between the two objects, so keep them separate.
    y,x = np.indices((9,6))
    depth = np.full(x.shape,1.)
    depth[:,1] = .97
    points = np.stack((x*depth/300,y*depth/300,depth),axis=-1)
    parts = (np.nonzero(x<=1),np.nonzero(x==2))
    assert len(tuple(perception.proposal_components(parts,points,1,np.zeros(3),calibrated=True)))==2
    # The cascade was trained with a merged foreground silhouette.
    assert len(tuple(perception.proposal_components(parts,points,1,np.zeros(3))))==1


def test_a_clear_surface_outranks_a_tiny_fragment_only_after_the_closer_look():
    model = Model("lamp",[{"request":9.},{"request":7.}])
    def choose_fragment(pixels,closer):
        return ranking.decide("lamp",model.request,*model.looks(),np.array(pixels),ranking.calibration(),closer=closer)
    assert choose_fragment([45,200],False)[:2]==(None,"ambiguous")
    assert choose_fragment([45,200],True)[:2]==(1,"selected")
    assert choose_fragment([200,200],True)[:2]==(None,"ambiguous")


def test_a_high_absolute_score_does_not_overrule_a_better_rival():
    index,evidence = choose("teapot",[{"request":7.,"lamp":7.6}])
    assert index is None and evidence["status"]=="absent"
    assert evidence["margin"] < -ranking.RIVAL_LEAD


def test_the_isolated_surface_can_contradict_a_context_match():
    model = Model("teapot",[{"request":6.}])
    context,alone = model.looks()
    isolated = np.array([model.vector({"request":1.,"lamp":12.})])
    def ask(foreground):
        return ranking.decide("teapot",model.request,context,foreground,np.array([400]),ranking.calibration(),closer=True)
    assert ask(alone)[0]==0
    assert ask(isolated)[0] is None


def test_a_request_does_not_compete_with_its_own_name():
    names = ("mug","cup","water bottle","bottle","toy car","toy truck","can")
    allowed = lambda query:{n for n,ok in zip(names,ranking.rival_mask(query,names)) if ok}
    assert allowed("cup")=={"water bottle","bottle","toy car","toy truck","can"}
    assert allowed("red water bottle")=={"mug","cup","toy car","toy truck","can"}
    assert "toy truck" in allowed("toy car")


def test_shape_that_exists_only_in_depth_reaches_the_model():
    """One flat colour everywhere: a ball and a flat disc give the same colour crop but different shaded ones."""
    rgb = np.full((120,160,3),120,np.uint8)
    v,u = np.mgrid[:120,:160]
    r2 = ((v-60)**2+(u-80)**2)/20.**2
    ys,xs = np.nonzero(r2<.95)
    flat = np.full((120,160),.7)
    ball = flat-.03*np.sqrt(np.clip(1-r2,0,1))
    shown = [ranking.views(candidate(ys,xs,d),rgb,d,CAMERA)[0].astype(int) for d in (flat,ball)]
    assert shown[0][ys.min()-ys.min()+15:25,15:25].std()<2.
    assert np.abs(shown[0]-shown[1]).max()>25


def test_refusals_say_what_was_seen_and_what_to_try():
    _,evidence = choose("hammer",[{"request":5.,"axe":8.}])
    text = ranking.explain("hammer","absent",evidence)
    assert '"hammer"' in text and '"axe"' in text and "Try" in text
    _,evidence = choose("jar",[{"request":-2.,"flag":3.}])
    assert "flag" not in ranking.explain("jar","absent",evidence)
    assert "More than one" in ranking.explain("candle","ambiguous",{})
    assert "no separate object" in ranking.explain("cup","absent",{})


def tracker(query, matches, **options):
    model = Model(query,matches)
    return perception.SemanticTracker(camera=CAMERA,query=query,score=model.score,cache={},confirm=None,
                                      embed=model.embed,reference=options.pop("reference",None),**options)


@pytest.mark.parametrize("selector",["calibrated","cascade"])
def test_tracker_uses_its_selectors_proposals_without_mutating_camera(monkeypatch,selector):
    rgb,depth,found = scene(1)
    calls = []
    def proposals(rgb,depth,camera):
        calls.append(camera.get("calibrated_proposals",False))
        return found
    monkeypatch.setattr(perception,"SELECTOR",selector)
    monkeypatch.setattr(perception,"discover_candidates",proposals)
    chosen = perception.SemanticTracker(CAMERA,"teapot",None,{},None,None,None)
    chosen.competition = object()  # A calibrated model is available. This test only observes discovery.
    monkeypatch.setattr(chosen,"_choose",lambda *args:None)
    chosen.recognize(rgb,depth,0.,CAMERA)
    chosen.update(rgb,depth,.1)
    assert calls==[selector=="calibrated"]*2
    assert "calibrated_proposals" not in CAMERA


def test_the_tracker_uses_the_calibrated_selector_and_refuses_with_its_reason(monkeypatch):
    rgb,depth,found = scene(2)
    monkeypatch.setattr(perception,"discover_candidates",lambda *_:found)
    chosen = tracker("teapot",[{"request":1.,"apple":7.},{"request":9.}])
    chosen.recognize(rgb,depth,0.,CAMERA)
    assert chosen.error is None and chosen.selection["method"]=="calibrated"
    assert chosen.estimates[perception.LABEL] is found[1].estimate
    refused = tracker("teapot",[{"request":1.,"apple":7.},{"request":5.,"lamp":9.}])
    refused.recognize(rgb,depth,0.,CAMERA)
    assert refused.selection is None and refused.error.evidence["status"]=="absent"
    assert '"lamp"' in str(refused.error)


def test_a_description_the_views_do_not_support_still_refuses(monkeypatch):
    rgb,depth,found = scene(1)
    monkeypatch.setattr(perception,"discover_candidates",lambda *_:found)
    asked = []
    chosen = tracker("teapot with a lid",[{"request":9.}],supports_clause=lambda views,full,bare:asked.append(bare))
    chosen.recognize(rgb,depth,0.,CAMERA)
    assert asked==["teapot"] and chosen.error.evidence["status"]=="unsupported_description"


def test_a_shallow_surface_needs_a_sure_selection():
    base = dict(status="selected",method="calibrated",runner_up=0.)
    assert perception._supports_shallow_lock(dict(base,confidence=.995))
    assert not perception._supports_shallow_lock(dict(base,confidence=.96))
    assert not perception._supports_shallow_lock(dict(base,confidence=float("nan")))


def test_the_calibration_belongs_to_the_shipped_names(monkeypatch):
    fitted = ranking.calibration()
    assert len(fitted["rivals"])==len(ranking.rivals())
    ranking.calibration.cache_clear()
    monkeypatch.setattr(ranking,"rivals",lambda:("cup",))
    with pytest.raises(ValueError,match="calibrate-recognition"):
        ranking.calibration()
    ranking.calibration.cache_clear()


def test_the_describing_word_competes_with_the_whole_phrase():
    """A fish must not pass for a fish-shaped spoon, though the phrase fits it better than any other name."""
    fitted = ranking.calibration()
    model = Model("fish-shaped spoon",[{"request":7.,"fish":9.},{"request":0.,"book":8.}])
    context,alone = model.looks()
    fish = fitted["rivals"][ranking.rivals().index("fish")]
    ask = lambda **options:ranking.decide("fish-shaped spoon",model.request,context,alone,np.array([400,400]),fitted,closer=True,**options)
    assert ask()[1]=="selected"
    assert ask(modifier=fish)[1]=="absent"
    model = Model("avocado sticker",[{"request":10.,"avocado":10.5}])
    assert ranking.decide("avocado sticker",model.request,*model.looks(),
                          np.array([400]),fitted,closer=True,modifier=fitted["rivals"][ranking.rivals().index("avocado")])[1]=="absent"


def test_a_saved_picture_helps_a_weak_name_match_but_not_a_missing_one():
    fitted = ranking.calibration()
    def ask(match, memory):
        model = Model("jar",[match,{"book":8.}])
        return ranking.decide("jar",model.request,*model.looks(),
                              np.array([400,400]),fitted,closer=True,memory=memory)
    weak = {"request":5.,"soda can":6.}
    assert ask(weak,None)[1]=="absent" and ask(weak,1)[1]=="absent"
    index,_,evidence = ask(weak,0)
    assert index==0 and evidence["branch"]=="saved-picture"
    assert ask({"request":0.,"soda can":8.},0)[1]=="absent"
    assert ranking.remembered(np.array([.95,.85]))==0
    assert ranking.remembered(np.array([.95,.94])) is None and ranking.remembered(np.array([.88,.5])) is None


def settled(margins):
    """``settle`` with a stand-in for ``decide``: each name's margin above the bar for each object."""
    def ask(name, slack):
        best = int(np.argmax(margins[name]))
        return (best,"selected",{}) if margins[name][best]>=-slack else (None,"absent",{})
    return {name:found[0] for name,found in ranking.settle(ask,list(margins)).items()}


def test_the_last_of_several_names_may_match_a_little_less_clearly():
    weak = -ranking.JOINT/2
    assert settled({"cup":[3.,-9.,-9.],"book":[-9.,2.,-9.],"fish":[-9.,-9.,weak]})=={"cup":0,"book":1,"fish":2}
    assert settled({"cup":[3.,-9.],"fish":[-9.,-2*ranking.JOINT]})=={"cup":0,"fish":None}
    assert settled({"fish":[-9.,weak]})=={"fish":None}                              # nothing else is settled
    assert settled({"cup":[weak,-9.,-9.],"book":[-9.,2.,-9.],"fish":[-9.,-9.,weak]})=={"cup":None,"book":1,"fish":None}


def test_two_names_never_share_an_object():
    assert settled({"cup":[3.,-9.],"bucket":[2.,-9.]})=={"cup":None,"bucket":None}
    assert settled({"cup":[3.,-9.],"bucket":[-ranking.JOINT/2,-9.]})=={"cup":None,"bucket":None}


def test_several_named_objects_are_found_in_one_view():
    rgb,depth,found = scene(2)
    class Two(Model):
        def describe(self, label, templates):
            fitted = ranking.calibration()
            return fitted["rivals"][ranking.rivals().index(label)]
    model = Two("teapot",[{"candle":9.},{"hammer":9.}])
    seen = ranking.locate(found,["hammer","candle"],rgb,depth,CAMERA,model,closer=finer(rgb,depth))
    assert seen["hammer"][0] is found[1] and seen["candle"][0] is found[0]
    seen = ranking.locate(found,["hammer","umbrella"],rgb,depth,CAMERA,model,closer=finer(rgb,depth))
    assert seen["umbrella"][0] is None and seen["umbrella"][1]["status"]=="absent"
    assert {n:e["status"] for n,(_,e) in ranking.locate([],["cup"],rgb,depth,CAMERA,model,closer=finer(rgb,depth)).items()}=={"cup":"absent"}


def test_an_object_shown_by_a_person_is_found_by_its_looks_and_only_that_one():
    rgb,depth,found = scene(2)
    box,other = {"book":8.,"eraser":7.},{"apple":9.}
    model = Model("sponge",[box,other])
    assert ranking.select(found,"sponge",rgb,depth,CAMERA,model,closer=finer(rgb,depth))[0] is None
    shown = [ranking.example(found[0],rgb,depth,CAMERA,Model("sponge",[box]))]
    picked,evidence = ranking.select(found,"sponge",rgb,depth,CAMERA,model,examples=shown,closer=finer(rgb,depth))
    assert picked is found[0] and evidence["branch"]=="shown"
    elsewhere = Model("sponge",[{"hammer":8.},other])
    assert ranking.select(found,"sponge",rgb,depth,CAMERA,elsewhere,examples=shown,closer=finer(rgb,depth))[0] is None
    with pytest.raises(ValueError,match="shown object"):
        ranking.select(found,"sponge",rgb,depth,CAMERA,model,examples=[[float("nan")]*768])


def test_the_damping_only_shrinks():
    fitted = ranking.calibration()
    for name in ("damping","damping_alone"):
        size = np.linalg.eigvalsh(fitted[name]@fitted[name].T)
        assert size.min()>=-1e-6 and size.max()<1.


def overhead(*boxes):
    """A frame from straight above a counter: (rows, columns, height above the counter) in the detailed picture."""
    camera = dict(width=640,height=480,fx=800.,fy=800.,cx=319.5,cy=239.5,pixel_scale=4.,work_volume=((-1.,-1.,-.01),(1.,1.,.6)),
                  T_mount_camera=[1.,0.,0.,0., 0.,-1.,0.,0., 0.,0.,-1.,1., 0.,0.,0.,1.])
    depth = np.full((480,640),1.)
    for rows,columns,height in boxes:
        depth[rows,columns] = 1.-height
    return np.full((480,640,3),120,np.uint8),depth,camera


BOOK,HAND = np.s_[100:200],np.s_[200:290]


def test_a_large_thing_resting_on_the_counter_is_seen_but_a_hand_in_the_air_is_not():
    found = perception.discover_candidates(*overhead((BOOK,HAND,.03)))
    assert [c.large for c in found]==[True] and found[0].estimate.visible_px>7200
    assert perception.discover_candidates(*overhead((BOOK,HAND,.31)))==()
    assert perception.discover_candidates(*overhead((np.s_[50:400],np.s_[50:500],.03)))==()     # a shelf, not an object
    assert [c.large for c in perception.discover_candidates(*overhead((np.s_[100:140],np.s_[200:240],.03)))]==[False]


def test_a_large_thing_can_be_found_but_is_never_lifted(monkeypatch):
    rgb,depth,camera = overhead((BOOK,HAND,.03))
    model = Model("book",[{"request":8.}])
    found = perception.discover_candidates(rgb,depth,camera)
    assert ranking.locate(found,["book"],rgb,depth,camera,model)["book"][0] is found[0]
    tracker = SimpleNamespace(query="book",competition=Model("book",[{"request":8.}]),reference=None,point=None,examples=None,album=None)
    with pytest.raises(perception.SelectionError,match="too large") as refused:
        perception.SemanticTracker._select_calibrated(tracker,found,rgb,depth,camera)
    assert refused.value.evidence["status"]=="too_large"


def test_a_refusal_says_where_the_closest_match_is_so_a_person_can_be_asked():
    rgb,depth,found = scene(2)
    chosen,evidence = ranking.select(found,"teapot",rgb,depth,CAMERA,Model("teapot",[{"apple":7.},{"request":.5}]))
    assert chosen is None and evidence["closest"] in [list(c.estimate.pos_base) for c in found]


def test_a_sure_match_is_taken_at_once_and_an_unsure_one_asks_for_a_closer_picture():
    rgb,depth,found = scene(1)
    ask = lambda match:ranking.select(found,"teapot",rgb,depth,CAMERA,Model("teapot",[match]))
    picked,evidence = ask({"request":12.})
    assert picked is found[0] and evidence["looks"]=="first" and "look_again" not in evidence
    picked,evidence = ask({"request":1.,"apple":7.})
    assert picked is None and evidence["look_again"]


def test_the_closer_picture_can_settle_a_request_but_alone_never_lowers_the_bar():
    index,evidence = choose("teapot",[{"request":4.,"lamp":6.}],[{"request":12.}])
    assert index==0 and evidence["looks"]=="closer"
    index,evidence = choose("teapot",[{"request":4.,"lamp":6.}])
    assert index is None and evidence["confidence"]<evidence["threshold"]


def test_the_robot_asks_only_when_the_object_fits_no_other_name():
    """An unnamed object that may be the one asks. One that is clearly something else is a plain refusal."""
    outcomes = {}
    for name,match in (("nameless",{"request":4.5,"lamp":5.3,"candle":5.3}),("a lamp",{"request":4.5,"lamp":5.3})):
        index,evidence = choose("teapot",[match])
        assert index is None
        outcomes[name] = evidence["status"]
    assert outcomes=={"nameless":"unsure","a lamp":"absent"}
    assert "Point at it" in ranking.explain("teapot","unsure",{})


def test_a_question_carries_the_picture_and_places_to_point_at(monkeypatch):
    rgb,depth,found = scene(2)
    monkeypatch.setattr(perception,"discover_candidates",lambda *_:found)
    monkeypatch.setattr(ranking,"decide",lambda *a,closer,**k:(None,"unsure" if closer else "absent",
                                                              dict(closest=1,margin=0.,nearest_name=None,look_again=not closer)))
    asked = tracker("teapot",[{},{}])
    asked.recognize(rgb,depth,0.,CAMERA)
    assert asked.looking_again and "question" not in asked.error.evidence
    asked.look_closer(*finer(rgb,depth))
    question = asked.error.evidence["question"]
    assert asked.error.evidence["status"]=="unsure" and asked.selection is None and not asked.looking_again
    assert question["guess"]==1 and question["picture"].startswith("data:image/png;base64,")
    left,top,right,bottom = question["objects"][1]["box"]
    assert (left,top,right,bottom)==(55,40,75,60) and (question["width"],question["height"])==(160,120)

    answered = tracker("teapot",[{},{}],point=question["objects"][1]["point"])
    monkeypatch.setattr(ranking,"example",lambda *_,**__:[0.]*768)
    answered.recognize(rgb,depth,0.,CAMERA)
    assert answered.estimates[perception.LABEL] is found[1].estimate and answered.selection["method"]=="pointed"
    missed = tracker("teapot",[{},{}],point=(150,5))
    missed.recognize(rgb,depth,0.,CAMERA)
    assert missed.selection is None and missed.error.evidence["status"]=="absent"


def test_without_a_closer_picture_the_first_refusal_stands(monkeypatch):
    rgb,depth,found = scene(1)
    monkeypatch.setattr(perception,"discover_candidates",lambda *_:found)
    unsure = tracker("teapot",[{"request":1.,"apple":7.}])
    unsure.recognize(rgb,depth,0.,CAMERA)
    unsure.recognize(rgb,depth,1.,CAMERA)
    assert unsure.selection is None and unsure.error.evidence["status"]=="absent"


def test_the_list_knows_near_names_that_no_one_wrote_down_for_a_test():
    names = set(ranking.rivals())
    assert {"crab","lobster","octopus","knife","saw"}<=names and len(names)>2000
    rival = lambda query:{n for n,ok in zip(ranking.rivals(),ranking.rival_mask(query,ranking.rivals())) if ok}
    assert "lobster" in rival("crab") and "knife" in rival("saw")
    assert not {"handsaw","saw"}&rival("saw") and not {"aeroplane","airplane"}&rival("airplane")
    assert not {"cup","mug","coffee mug"}&rival("mug")


def test_an_everyday_two_word_name_is_not_split_but_a_new_phrase_is():
    assert ranking.describing_word("water bottle")=="" and ranking.describing_word("fish-shaped spoon")=="fish"


def test_a_rooms_own_pictures_count_only_after_the_name_failed_in_the_closer_picture():
    """Several names at once use the same rule as one name: the pictures of a room's model help, and the answer says so."""
    visible = [SimpleNamespace(crop=None,foreground=0),SimpleNamespace(crop=None,foreground=1)]
    album = SimpleNamespace(alike=lambda crops,model:np.array([.95,.40]))
    def ask(name_finds):
        return lambda memory: ((1,"selected",dict(branch="joint")) if name_finds else (0,"selected",dict(branch="saved-picture")) if memory==0
                               else (None,"unsure",{}))
    assert ranking._with_album(ask(False),album,visible,None,None)[0] is None               # the first picture alone never asks for it
    index,_,evidence = ranking._with_album(ask(False),album,visible,None,"closer")
    assert index==0 and evidence["matched_by"]=="picture"
    index,_,evidence = ranking._with_album(ask(True),album,visible,None,"closer")
    assert index==1 and evidence["matched_by"]=="name"
    assert ranking._with_album(ask(False),None,visible,None,"closer")[0] is None


@pytest.mark.parametrize("closer",(False,True))
@pytest.mark.parametrize("view",("context","alone","both"))
def test_numbers_the_model_could_not_compute_refuse_and_never_hide_a_second_copy(closer, view):
    model = Model("cup",[{"request":14.},{"request":14.}])
    looks = dict(zip(("context","alone"),model.looks()))
    ask = lambda:ranking.decide("cup",model.request,looks["context"],looks["alone"],np.array([900,900]),ranking.calibration(),closer=closer)
    assert ask()[:2]==(None,"ambiguous")
    for name in looks if view=="both" else (view,):
        looks[name][1] = np.nan
    index,status,evidence = ask()
    assert (index,status)==(None,"absent") and evidence["invalid"] and not evidence.get("look_again")
    assert "could not be read" in ranking.explain("cup",status,evidence)


def test_a_saved_picture_that_cannot_be_compared_refuses():
    rgb,depth,found = scene(1)
    model = Model("cup",[{"request":16.}])
    picked,evidence = ranking.select(found,"cup",rgb,depth,CAMERA,Broken(model),reference=np.ones(768),closer=finer(rgb,depth))
    assert picked is None and evidence["status"]=="absent" and evidence["invalid"]


class Broken:
    """Answers as another model, but cannot read the plain crops that a saved picture is compared with."""
    def __init__(self, model):
        self.model,self.describe = model,model.describe

    def embed(self, crops):
        return np.full((len(crops),768),np.nan) if len(crops)==len(self.model.matches) else self.model.embed(crops)


@pytest.mark.parametrize("value",(np.nan,-1.,2.))
def test_invalid_scores_in_the_earlier_selector_refuse_instead_of_crashing(value):
    rgb,depth,found = scene(1)
    model = tracker("cup",[{"request":16.}])
    model.competition,model.score = None,lambda crops,query:np.full(len(crops),value)
    model._choose(tuple(found),rgb,depth,CAMERA)
    assert "invalid scores" in str(model.error) and model.error.evidence["status"]=="ambiguous"
    assert model.selection is None and not model.looking_again
