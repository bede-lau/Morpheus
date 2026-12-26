"""Paired statistics for comparing two policies on the same starts. Exact where that is cheap, no dependencies.

``gained`` counts starts that only the candidate completed, ``lost`` those that only the incumbent completed.
"""
from functools import lru_cache
import math


def wilson(k, n, z=1.96):
    """95% range for one success rate."""
    if not n:
        return 0.,1.
    p,d = k/n,1+z*z/n
    c,h = (p+z*z/(2*n))/d,z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0.,c-h),min(1.,c+h)


def better(gained, lost):
    """One-sided exact McNemar test: the chance of at least this many gains if neither policy were better."""
    n = gained+lost
    return sum(math.comb(n,k) for k in range(gained,n+1))/2**n


def _score(gained, lost, n, d):
    """Tango's score statistic for a true difference ``d`` in success rates."""
    a,b,c = 2*n,-gained-lost+(2*n-gained+lost)*d,-lost*d*(1-d)
    q = max(0.,(math.sqrt(max(0.,b*b-4*a*c))-b)/(2*a))      # share of starts lost, given d
    variance = n*(2*q+d*(1-d))
    top = gained-lost-n*d
    return math.copysign(math.inf,top) if variance<=0 and top else top/math.sqrt(variance) if variance>0 else 0.


@lru_cache(maxsize=4096)
def difference(gained, lost, n, z=1.96):
    """Tango range for candidate rate minus incumbent rate. It stays honest when nothing differed."""
    if not n:
        return -1.,1.
    def edge(outside, inside, sign):
        for _ in range(60):
            middle = (outside+inside)/2
            if sign*_score(gained,lost,n,middle)>z:
                outside = middle
            else:
                inside = middle
        return inside
    point = (gained-lost)/n
    return edge(-1.,point,1),edge(1.,point,-1)


def none_in(n, confidence=.95):
    """Highest event rate still compatible with seeing no event in ``n`` starts."""
    return 1-(1-confidence)**(1/n) if n else 1.


def chance(n, gain, loss, passes):
    """Probability that ``passes(gained, lost)`` holds over ``n`` starts with these true rates."""
    total,same = 0.,1-gain-loss
    log = lambda count,rate: 0. if not count else count*math.log(rate) if rate>0 else -math.inf
    for g in range(n+1):
        for l in range(n+1-g):
            p = math.exp(math.lgamma(n+1)-math.lgamma(g+1)-math.lgamma(l+1)-math.lgamma(n-g-l+1)
                         +log(g,gain)+log(l,loss)+log(n-g-l,same))
            if p>1e-13 and passes(g,l):     # the rest cannot change the answer
                total += p
    return min(1.,total)
