"""Rank held-out aborts against the other trials at risk at the same time."""
from numba import njit
import numpy as np

# %% For each abort time, accumulate rank counts among trials at risk just before t.
# A Fenwick tree stores counts by hazard rank as intervals enter and leave the risk set.
@njit
def adjust(tree,rank,change):
    while rank < len(tree):
        tree[rank] += change
        rank += rank & -rank

@njit
def below_or_equal(tree,rank):
    total = 0
    while rank>0:
        total += tree[rank]
        rank -= rank & -rank
    return total

@njit
def incident_auc(start,stop,rank,events):
    enter,leave = np.argsort(start),np.argsort(stop)
    cases = np.flatnonzero(events)
    cases = cases[np.argsort(stop[cases])]
    scores = np.full(len(start),np.nan)
    tree = np.zeros(rank.max()+1,np.int64)
    i=j=k=0
    while k<len(cases):
        t = stop[cases[k]]
        while i<len(enter) and start[enter[i]]<t:
            adjust(tree,rank[enter[i]],1)
            i+=1
        while j<len(leave) and stop[leave[j]]<t:
            adjust(tree,rank[leave[j]],-1)
            j+=1
        z=k
        while z<len(cases) and stop[cases[z]]==t:
            adjust(tree,rank[cases[z]],-1)
            z+=1
        n = i-j-(z-k)
        if n>0:
            for case in cases[k:z]:
                r=rank[case]
                scores[case]=(below_or_equal(tree,r-1)+below_or_equal(tree,r))/(2*n)
        for case in cases[k:z]:
            adjust(tree,rank[case],1)
        k=z
    return scores
