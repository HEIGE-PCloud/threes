"""Independent arithmetic and Bellman-inequality checks. Run with python3 verify.py."""
from collections import Counter
from functools import lru_cache
from math import comb, lcm

import bound

def witness():
    # Assume every bonus opportunity comes first in its 21-card period.
    # We can freely pick any ordinary permutation for each of the first
    # 441 decks. Only the next seven ordinary tiles matter.
    for missed in range(9):
        values = []
        for k in range(missed+1, 265):
            j = k-missed
            low = 12 if k>=256 else 6
            values.append(low * (2 if 247<=j<=255 else 1))
        assert sum(values) == 1692
        moves = 441*12+7+len(values)-9
        assert 23+21*263 <= moves < 23+21*264
        assert 441*24+sum(values)+3*3 == sum(3<<i for i in range(12))
        print('missed',missed,'actual',len(values),'last move',moves,
              'counts',dict(sorted(Counter(values).items())))
    assert (9+22+21*8)//12*24 + (9+22+21*8)%12 > 16*24
    assert 9+22+21*(247-1) > 16*96

def direct(r):
    # Analytic enumeration by ordinary counts left before the bonus reset.
    # Histories ending early in a cycle are marginalized here.
    n=abs(r)
    for k in range(max(1,r)):
        if r>0 and k>=12:
            yield (),n-12,21
            continue
        prior=(k,) if r>0 else ()
        left=12-(n-len(prior))
        if left<=0:
            yield prior,left or 21,21
        else:
            yield prior,21-left,21-left
            for j in range(left):
                yield prior+(12-left+j,),left-20,1

def verify(F):
    # Denominator 693 for the 4 flag patterns by hypergeometric counting.
    assert 2*comb(4,1)*99 == comb(12,5)
    assert 2*comb(4,3)*99 == comb(12,7)
    assert 7*comb(3,2)==comb(7,2)
    patterns=[((),680),((5,),6),((7,),6),((5,7),1)]
    # Express every bonus law as integer weights with denominator 180.
    den=lcm(9,12,15,18)
    laws=[]
    for h in range(3,7):
        law=Counter(2**(i+j+1) for i in range(h) for j in range(3))
        laws.append([(v,k*den//(3*h)) for v,k in law.items()])
        assert sum(w for v,w in laws[-1])==den

    # Separate exact-integer lower-bound check, using no rounded bonus steps
    # and no precomputed stage masks from the solver.
    schedules={r:list(direct(r)) for r in bound.STATES}
    for r,paths in schedules.items():
        assert sum(w for q,nxt,w in paths)==21*max(1,r)
        assert all(nxt in bound.STATES for q,nxt,w in paths)
    for x in range(4094,2048,-2):
        @lru_cache(None)
        def evaluate(y,nxt,targets):
            # Return exact numerators scaled by den ** remaining bonuses.
            if y>=4096:
                return (0,)*4
            if y in targets[0]:
                return (bound.S*den**(len(targets)-1),)*4
            if len(targets)==1:
                return F[y+8][nxt]
            children=[sum(w*evaluate(y+v,nxt,targets[1:])[j] for v,w in law)
                      for j,law in enumerate(laws)]
            return tuple(min(children[j:]) for j in range(4))
        for r,paths in schedules.items():
            total=[0]*4
            for qs,nxt,w in paths:
                for tests,weight in patterns:
                    # Which bonus counts are possible at an indicated prefix?
                    targets=[[] for _ in range(len(qs)+1)]
                    for c in tests:
                        lo=sum(q<c for q in qs)
                        hi=sum(q<=c for q in qs)
                        for count in range(lo,hi+1):
                            targets[count].append(4095-(c-4))
                    values=evaluate(x,nxt,tuple(map(tuple,targets)))
                    mult=w*weight*den**(2-len(qs))
                    for j,v in enumerate(values):
                        total[j]+=v*mult
            scale=693*21*max(1,r)*den**2
            for j in range(4):
                gap=total[j]-F[x][r][j]*scale
                assert 0<=gap<=3*scale,(x,r,j,gap)
        evaluate.cache_clear()
    assert all(F[x][r][0]>=794318160159 for x in range(2050,2570,2)
               for r in bound.STATES)
    print('Verified all',len(bound.STATES)*4*len(range(4094,2048,-2)),
          'Bellman inequalities using integer arithmetic.')

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Checks require assertions enabled.')
    witness()
    verify(bound.solve())
