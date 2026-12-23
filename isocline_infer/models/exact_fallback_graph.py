"""Bounded auxiliary registry for repeated direct-eager fallback shapes."""
from collections import Counter
import os

FLAG = "ISOCLINE_INFER_EXPERIMENTAL_EXACT_FALLBACK_GRAPHS"


def capacity():
    n=int(os.environ.get(FLAG,"0"))
    if not 0<=n<=4:
        raise ValueError("Exact fallback graph capacity must be 0..4")
    return n


class ExactFallbackAdmission:
    """Separate quota; capture on the second sighting, no eviction.

    The key space is bounded by the trusted ragged-block policy. Admission
    does not change a normal bucket, or a gathered decode path.
    """
    def __init__(self,limit):
        self.limit=limit
        self.seen=Counter()
        self.entries={}
        self.frozen=False

    def admit(self,key):
        if key in self.entries:
            return True
        if self.frozen or len(self.entries)>=self.limit:
            return False
        self.seen[key]+=1
        return self.seen[key]>=2
