"""Turn a room instruction into typed steps, or say why not. Rules only: no model, key or network.

``parse`` reads the words. ``validate`` is the gate that every plan passes, also one that something else proposed.
Whatever is not clearly understood is refused, because a refusal costs a sentence and a wrong guess costs a wrong move.
"""
from dataclasses import dataclass, field
import re

from .semantic_request import UnsupportedRequest, claims_functional_state, parts

MAX_STEPS = 6
MAX_TEXT = 600
SIDES = ("left","right","front","behind")
DIRECTIONS = ("left","right","forward","back")
REASONS = {
    "not_understood":"I could not read that as a list of moves. Try: put the cup on the book, then put the lemon beside it.",
    "unsupported_action":"I can pick things up, put them down, or push them to one side.",
    "unsupported_push":"I can only push something left, right, forward or back. To put it on or beside something, say put.",
    "stands_on_another":"An earlier step put that object on something, so a push could make it fall.",
    "unsupported_relation":"I can put things on something, beside something, or to one side. Not in, under or between.",
    "unsupported_quantity":"Name each object on its own.",
    "unsupported_condition":"I cannot follow conditions, exceptions or choices. Say exactly what to move.",
    "unsupported_description":"A camera cannot check that description.",
    "ambiguous_reference":"Which object do you mean? Name it.",
    "missing_destination":"Where should it go?",
    "missing_object":"What should I move?",
    "too_many_steps":f"That is more than {MAX_STEPS} steps. Ask for fewer at a time.",
    "hand_full":"I have one hand. Say where to put the first object before I pick up another.",
    "self_reference":"An object cannot be put on or beside itself.",
    "supports_another":"An earlier step put something on that object, so moving it could drop it.",
}
CLARIFY = {"ambiguous_reference","missing_destination","missing_object"}


class Unresolved(ValueError):
    def __init__(self, code, detail=None):
        super().__init__(" ".join(filter(None,(REASONS[code],detail))))
        self.code = code


class Clarify(Unresolved):
    """The person can answer a question."""


class Refuse(Unresolved):
    """The person has to ask for something else."""


def _no(code, detail=None):
    raise (Clarify if code in CLARIFY else Refuse)(code,detail)


@dataclass(frozen=True)
class To:
    relation: str               # on, beside or direction
    reference: str | None = None
    side: str | None = None


@dataclass(frozen=True)
class Step:
    id: int
    action: str                 # move, push or hold
    target: str
    to: To | None = None
    said: dict = field(default_factory=dict,compare=False)     # the word that stood for a name

    def names(self):
        return [n for n in (self.target,self.to and self.to.reference) if n]


@dataclass(frozen=True)
class Plan:
    steps: tuple

    def names(self):
        return list(dict.fromkeys(n for s in self.steps for n in s.names()))

    def to_json(self):
        rows = []
        for s in self.steps:
            to = None
            if s.to is not None:
                to = dict(relation=s.to.relation)
                if s.to.relation!="direction":
                    to["reference"] = s.to.reference
                if s.to.relation!="on":
                    to["side"] = s.to.side
            rows.append(dict(id=s.id,action=s.action,target=s.target,to=to,said=dict(s.said)))
        return rows


def describe(step):
    if step.action=="hold":
        return f"Pick up the {step.target} and hold it"
    to = step.to
    if to.relation=="direction":
        return f"{step.action.capitalize()} the {step.target} "+(to.side if to.side in ("forward","back") else "to the "+to.side)
    where = dict(left="to the left of",right="to the right of",front="in front of",behind="behind").get(to.side,to.relation)
    return f"Put the {step.target} {where} the {to.reference}"


def compact(plan):
    rows = []
    for s in plan.steps:
        if s.to is None:
            rows.append([s.action,s.target])
        elif s.to.relation=="direction":
            rows.append([s.action,s.target,"direction",s.to.side])
        else:
            rows.append([s.action,s.target,s.to.relation,s.to.reference,*([s.to.side] if s.to.side else [])])
    return rows


# Words --------------------------------------------------------------------------------------------------------------
_CONDITION = set("if unless not never no without or either neither nor except excluding instead until while when whenever "
                 "maybe perhaps otherwise dont cannot cant wont avoid skip".split())
_QUANTITY = set("all both every everything each two three four five six seven eight nine ten several many few some any "
                "pair lots most half twice".split())
_VAGUE = set("them they these those this that there here other another one ones same thing things something".split())
_NOWHERE = set("somewhere elsewhere anywhere away".split())
_MOVE = {"put":"putting","place":"placing","set":"setting","move":"moving","shift":"shifting","carry":"carrying",
         "bring":"bringing","lay":"laying","stack":"stacking","take":"taking","position":"positioning","rest":"resting"}
_PICK = {"pick up":"picking up","lift up":"lifting up","lift":"lifting","grab":"grabbing","take":"taking","pick":"picking",
         "raise":"raising","hold":"holding"}
_PUSH = {"push":"pushing","slide":"sliding","shove":"shoving","nudge":"nudging"}
_OTHER = set("open close shut pull drag pour wipe clean wash rinse dry fill empty throw toss drop turn rotate flip spin "
             "tip shake cut slice chop peel stir mix press squeeze hand give pass fetch find go walk drive navigate look tell "
             "show swap switch exchange hide cover fold break cook heat eat drink kick hit poke touch tap build make sort "
             "arrange tidy return release let insert remove stop start wait".split())
_GERUND = {v:k for k,v in {**_PICK,**_MOVE,**_PUSH}.items()}
_VERBS = "|".join(sorted((*_MOVE,*_PICK,*_PUSH),key=len,reverse=True))
_POLITE = re.compile(r"(?:please|kindly|now|ok|okay|hey|hi|hello|robot|(?:can|could|would|will) you|i (?:want|need|would like|d like) you to|"
                     r"first(?:ly)?|second(?:ly)?|third(?:ly)?|then|next|also|just|finally|lastly|and|afterwards|after that|go ahead and)\b[ ,]*")
_TAIL = re.compile(r"[ ,]*\b(?:please|for me|thanks|thank you|now|too|as well)$")
_NAME = r"(?:the |a |an |your |my )?"
_RELATIONS = [(re.compile(rf"\b(?:{words})(?= |$)"),relation,side) for words,relation,side in (
    (r"(?:to|on|at) the left(?:[- ]hand)?(?: side)? of|left of","beside","left"),
    (r"(?:to|on|at) the right(?:[- ]hand)?(?: side)? of|right of","beside","right"),
    (r"in front of","beside","front"),
    (r"in back of|behind","beside","behind"),
    (r"on(?:to)? (?:the )?top of|on top of|onto|upon|atop|on","on",None),
    (r"next to|right next to|alongside|beside|close to|near to|near|adjacent to|by the side of|by","beside",None),
    (r"in|inside|into|within|under|underneath|beneath|below|between|among|above|over|around|against|off|from|out of|through|"
     r"across|with(?= the)",None,None))]
_DIRECTION = re.compile(r"(?:(?:over|further|a bit|a little|slightly) )?(?:(?:to|on|toward|towards) (?:the |your |my )?)?"
                        r"(left|right|forwards?|back|backwards?)(?:[- ]hand)?(?: side)?")
_WORDS = re.compile(r"[a-z]+(?:-[a-z]+)*")


def _clean(text):
    if not isinstance(text,str) or not 0<len(text.strip())<=MAX_TEXT:
        _no("not_understood")
    text = text.replace("\u2019","'").lower()
    if not re.fullmatch(r"[a-z ,.;:!?'\n-]+",text):
        _no("not_understood")
    text = " ".join(text.replace("'","").replace(":",",").replace("!",".").replace("?",".").split())
    words = set(_WORDS.findall(text))
    if words&_CONDITION:
        _no("unsupported_condition")
    if words&_QUANTITY:
        _no("unsupported_quantity")
    return text.strip(" .,;")


def _polite(text):
    while True:
        text = text.strip(" ,")
        match = _POLITE.match(text)
        shorter = _TAIL.sub("",text[match.end():] if match else text)
        if shorter==text:
            return text
        text = shorter


def _imperative(text):
    """'you have put X on Y' and 'putting X on Y' as 'put X on Y'."""
    text = re.sub(r"^(?:you|youve|you have|you are done|having)(?: have)? ","",_polite(text))
    for gerund,verb in sorted(_GERUND.items(),key=lambda row:-len(row[0])):
        if text.startswith(gerund+" "):
            return verb+text[len(gerund):]
    return text


def _sentences(text):
    """Clauses in the order of work. 'Before B, A' and 'B after A' both mean A, then B."""
    out = []
    # "After that" and its relatives only join sentences, so they must not read as an ordering word below.
    text = re.sub(r"\b(?:and )?(?:after that|afterwards|after this|after which)\b",", then",text)
    for sentence in filter(None,(s.strip(" ,") for s in re.split(r"[.;]",text))):
        sentence = _polite(sentence)
        match = re.fullmatch(r"(.+?),? but first,? (.+)",sentence)
        if match:
            out += [match[2],match[1]]
            continue
        words = re.findall(r"\b(before|after|once)\b",sentence)
        if len(words)>1:
            _no("not_understood")
        if not words:
            out.append(sentence)
            continue
        match = re.fullmatch(r"(before|after|once) ([^,]+), (.+)",sentence)
        if match:
            word,clause,main = match.groups()
        else:
            match = re.fullmatch(r"(.+?),? (before|after|once) (.+)",sentence)
            if not match:
                _no("not_understood")
            main,word,clause = match.groups()
        clause = _imperative(clause)
        out += [main,clause] if word=="before" else [clause,main]
    return out


def _name(text, code="not_understood"):
    text = re.sub(rf"^{_NAME}","",text.strip(" ,"))
    words = set(_WORDS.findall(text))
    if text=="it":
        return text
    if not text:
        _no("missing_object")
    if words&(_VAGUE|{"it"}):
        _no("ambiguous_reference",f'"{text}" could be more than one thing.')
    try:
        parts(text)
    except UnsupportedRequest:
        _no(code)
    if claims_functional_state(text):
        _no("unsupported_description",f'It cannot tell what "{text}" is by looking.')
    return text


def _destination(text):
    """Split 'the cup on the book' into 'the cup' and where it goes. The first place word decides."""
    found = [(m.start(),-m.end(),relation,side) for pattern,relation,side in _RELATIONS for m in [pattern.search(text)] if m]
    # A direction can only end a clause, and "on the left" is one although it starts like "on the book".
    for at in [0,*(m.end() for m in re.finditer(" ",text))]:
        match = _DIRECTION.fullmatch(text[at:])
        if match and (not found or at<=min(found)[0]):
            side = dict(forwards="forward",backwards="back",backward="back").get(match[1],match[1])
            return text[:at],To("direction",None,side)
    if not found:
        words = text.split()
        if words and words[-1] in {"down","else",*_NOWHERE}:
            _no("missing_destination")
        return text,None
    start,end,relation,side = min(found)
    if relation is None:
        _no("unsupported_relation")
    reference = text[-end:].strip()
    if not reference:
        _no("missing_destination")
    return re.sub(r" (?:down|back|over|up|back down|over there)$","",text[:start].rstrip()),To(relation,_name(reference),side)


def _clauses(text):
    """(verb kind or None, object phrase, destination) per clause."""
    rows = []
    for sentence in _sentences(text):
        for clause in re.split(r",| and (?=.)|\bthen\b",sentence):
            clause = _polite(clause)
            if not clause or clause in ("and","so"):
                continue
            first = clause.split()[0]
            match = re.match(rf"(?:{_VERBS})\b",clause)
            if match is None and first in _OTHER:
                _no("unsupported_action",f'I cannot "{first}".')
            rest = clause[match.end():].strip() if match else clause
            if match and match[0]=="set" and rest.startswith(("up ","off ")):
                _no("unsupported_action")
            rest = re.sub(r"^(?:down|up) ","",rest)
            thing,to = _destination(rest)
            if to is None and match and match[0] in ("bring","carry","take"):
                named_place = re.fullmatch(r"(.+) to ((?:the|a|an) .+)",rest)
                if named_place:
                    thing,to = named_place[1],To("on",_name(named_place[2]))
            kind = None
            if match:
                kind = "push" if match[0] in _PUSH else "pick" if match[0] in _PICK and to is None else "move"
            rows.append((kind,thing.strip(),to))
    return rows


def parse(text):
    text = _clean(text)
    steps,holding,latest,front,verb = [],None,None,None,None

    def named(phrase):
        name = _name(phrase)
        if name!="it":
            return name,None
        if latest is None and holding is None:
            _no("ambiguous_reference",'There is nothing before "it".')
        return holding or latest,"it"

    for kind,phrase,to in _clauses(text):
        if kind is None and not phrase and to is not None and front is None:
            front = to                          # "on the book, put the cup"
            continue
        if kind is None and verb not in ("move","push") or kind is None and to is None:
            _no("not_understood")               # "..., the lemon onto the book" borrows the verb before it
        if front is not None:
            if to is not None:
                _no("not_understood")
            to,front,kind = front,None,kind or "move"
        said = {}
        if kind!="pick" and not phrase:
            _no("missing_object")
        target,word = named(phrase)
        if word:
            said["target"] = word
        if holding is not None and target!=holding:
            _no("hand_full")
        if kind=="pick":
            holding = target
            verb = "pick"
            continue
        if to is None:
            _no("missing_destination")
        if to.reference is not None:
            was = holding                       # "pick up the cup and put it beside it" has no second object
            reference,word = named(to.reference)
            if word:
                said["reference"] = word
                if reference==target or was is not None:
                    _no("ambiguous_reference")
            to = To(to.relation,reference,to.side)
        action = "push" if (kind or verb)=="push" else "move"
        if action=="push" and holding is not None:
            _no("hand_full")
        steps.append(Step(len(steps)+1,action,target,to,said))
        holding,latest,verb = None,target,action
    if front is not None:
        _no("missing_object")
    if holding is not None:
        steps.append(Step(len(steps)+1,"hold",holding))
    return _check(steps)


def _check(steps):
    if not steps:
        _no("not_understood")
    if len(steps)>MAX_STEPS:
        _no("too_many_steps")
    on = {}
    for s in steps:
        if s.to is not None and s.to.reference==s.target:
            _no("self_reference")
        if s.target in on.values():
            _no("supports_another",f"That is the {s.target}.")
        if s.action=="push" and s.to.relation!="direction":
            _no("unsupported_push")
        if s.action=="push" and s.target in on:
            _no("stands_on_another")
        on.pop(s.target,None)
        if s.to is not None and s.to.relation=="on":
            on[s.target] = s.to.reference
        if s.action=="hold" and s is not steps[-1]:
            _no("hand_full")
    return Plan(tuple(steps))


def validate(proposal, text):
    """Check steps from anywhere against the request. Every object must be named in it, in the same words."""
    spoken = _clean(text)
    if not isinstance(proposal,list):
        _no("not_understood")
    if len(proposal)>MAX_STEPS:
        _no("too_many_steps")
    steps = []
    for i,row in enumerate(proposal,1):
        if not isinstance(row,dict) or set(row)-{"id","action","target","to","said"} or row.get("id")!=i:
            _no("not_understood")
        if row.get("action") not in ("move","push","hold"):
            _no("unsupported_action")
        to,row_to = None,row.get("to")
        if row["action"]!="hold":
            if not isinstance(row_to,dict) or set(row_to)-{"relation","reference","side"}:
                _no("missing_destination")
            relation,reference,side = (row_to.get(k) for k in ("relation","reference","side"))
            if relation not in ("on","beside","direction"):
                _no("unsupported_relation")
            allowed = dict(on=(None,),beside=(None,*SIDES),direction=DIRECTIONS)[relation]
            if side not in allowed or (reference is None)!=(relation=="direction"):
                _no("missing_destination")
            to = To(relation,reference,side)
        elif row_to is not None:
            _no("not_understood")
        said = row.get("said") or {}
        if not isinstance(said,dict) or not set(said)<={"target","reference"} or set(said.values())-{"it"}:
            _no("not_understood")
        step = Step(i,row["action"],row.get("target"),to,said)
        for name in (step.target,to and to.reference):
            if name is None and name is not step.target:
                continue
            if not isinstance(name,str) or _name(name)!=name or not re.search(rf"\b{re.escape(name)}\b",spoken):
                _no("not_understood")
        steps.append(step)
    return _check(steps)
