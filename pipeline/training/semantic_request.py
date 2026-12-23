"""Conservative English scope for a single visually described target."""
from functools import lru_cache
from pathlib import Path
import re

UNSUPPORTED = ("Unsupported lift request. Describe one object to pick up, with no "
               "negation, exclusions, alternatives, lists, or additional actions.")
_WORD = r"[a-z]+(?:-[a-z]+)*"
_PHRASE = re.compile(rf"(?:the |an? )?({_WORD}(?: {_WORD})*?)"
                     rf"(?: with (?:an? )?({_WORD}(?: {_WORD})*)| for ([a-z]+ing))?")
_STOP = frozenset("""
a an all also and another any anything as at both but by could each either else
everything except excluding every first from in into it last lift move neither no
nor not nothing of off on one only or other out over pick please put rather release
second set should some somebody something than that the them then there these this
those to together under unless up without would with for drop grab take stack open
close push pull rotate turn place grasp carry bring return hold remove ignore skip
leave avoid instead minus beside before after while when once until
""".split())
_FUNCTIONAL_STATES = frozenset("""
broken charged defective discharged functional functioning malfunctioning
nonfunctional non-functional non-working operational uncharged working
""".split())


class UnsupportedRequest(ValueError):
    pass


def head(query):
    return parts(query)[0]


def identity_parts(query):
    match = _phrase(query)
    return tuple(re.split(r"[ -]",match[1])), any(match.groups()[1:])


def claims_functional_state(query):
    groups = _phrase(query).groups()[:2]
    return any(_FUNCTIONAL_STATES.intersection(group.split()[:-1])
               for group in groups if group)


def parts(query):
    match = _phrase(query)
    *modifiers,last = match[1].split()
    modifiers = [re.sub(r"-(?:shaped|like)$","",word) for word in modifiers]
    *prefix,target = last.split("-")
    modifiers.extend(prefix)
    return target," ".join([*modifiers,*(group for group in match.groups()[1:] if group)])


@lru_cache(maxsize=1)
def _description_lexicon():
    with Path(__file__).with_name("semantic_description_lexicon.txt").open(encoding="ascii") as source:
        rows = [row.split() for row in source if not row.startswith("#") and row.strip()]
    return ({word for kind,word in rows if kind=="a"},{word for kind,word in rows if kind=="n"})


def descriptive_base(query):
    words = _phrase(query)[1].split()
    if len(words)==1 and "-" not in words[0]:
        return None
    adjectives,compounds = _description_lexicon()
    for i in range(len(words)):
        if "_".join(words[i:]) in compounds:
            return " ".join(words[i:]) if i else None
    *prefix,last = words
    if "-" in last and (last in adjectives or any(part in adjectives for part in last.split("-")[:-1])):
        prefix.extend(last.split("-")[:-1])
        words = [*prefix,last.split("-")[-1]]
    for i in range(len(prefix)-1,-1,-1):
        word = prefix[i]
        if word.endswith(("-shaped","-like")) or word in adjectives:
            return " ".join(words[i+1:])
    return None


def _phrase(query):
    match = _PHRASE.fullmatch(query)
    if (not match or len(query)>100 or
            any(part in _STOP for group in match.groups() if group
                for token in group.split() for part in token.split("-"))):
        raise UnsupportedRequest(UNSUPPORTED)
    return match
