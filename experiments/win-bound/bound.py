"""Certified lower bound on loss under the Threes shuffled-deck model.
Python 3.9+, standard library. All rounding in the DP is DOWN toward zero.
"""
from collections import Counter
from itertools import combinations
from math import comb
from sys import argv

S = 10**15
ZERO = (0,)*4
LOSS = (S,)*4
# Positive r: r slots left, opportunity still pending. Negative: already spent.
STATES = tuple(range(1,22)) + tuple(range(-1,-21,-1))
# Units are 3 printed points of mass. M=768,1536,3072,6144.
BONUSES = (2,4,8,16,32,64,128,256)

def flags():
    # Classify all orders of four each of 1,2,3. Bit 1 for the trap after
    # five ordinary cards and bit 2 for the trap after seven.
    counts = Counter()
    for ones in combinations(range(12),4):
        for twos in combinations(sorted(set(range(12))-set(ones)),4):
            bits = sum(bit for bit,i in ((1,5),(2,7))
                       if ones[-1]<i<=twos[0] or twos[-1]<i<=ones[0])
            counts[bits]+=1
    assert sum(counts.values())==comb(12,4)*comb(8,4)
    return counts

def schedules(r):
    # Each possible slot in this partial cycle and in the next cycle has
    # equal weight. The latter is relevant only if a reset is reached.
    n=abs(r)
    for first in (range(n) if r>0 else [-1]):
        for second in range(n,n+21):
            ordinary=0
            breaks=[]
            for i in range(n+21):
                if i==first or i==second:
                    breaks.append(ordinary)
                else:
                    ordinary+=1
                if ordinary==12:
                    break
            assert ordinary==12 and len(breaks)<=2
            used=i+1
            if used<n:
                nxt=(n-used)*(1 if first>=used else -1)
            else:
                nxt=(n+21-used)*(1 if second>=used else -1)
            assert nxt in STATES
            yield tuple(breaks), nxt

def distribution(r, patterns):
    out=Counter()
    for (breaks,nxt),weight in Counter(schedules(r)).items():
        # Between two bonuses the base x is constant. If a bonus occurs
        # after precisely 5 or 7 ordinary cards, check both sides of it.
        for bits,count in patterns.items():
            masks=tuple(bits & ((1 if a<=5<=b else 0) | (2 if a<=7<=b else 0))
                        for a,b in zip((0,)+breaks,breaks+(12,)))
            out[nxt,masks]+=weight*count
    assert sum(out.values())==sum(patterns.values())*21*max(1,r)
    return out

def bonus(children, monotone):
    # Each allowed M has w=3..6 uniform windows, each with 3 equal offsets.
    # For each lower bound on M take the worst expected loss, giving the
    # controller free choice of M *before* the window or tile is revealed.
    vals=[]
    for j in range(4):
        a,b,c,d,e,f,g,h=(v[j] for v in children)
        w=(a+b+c,b+c+d,c+d+e,d+e+f,e+f+g,f+g+h)
        vals.append(sum(w[:3+j])//(3*(3+j)))
    for j in (2,1,0):
        vals[j]=min(vals[j],vals[j+1])
    return tuple(vals) if monotone else (vals[0],)*4

def solve(monotone=True):
    patterns=flags()
    dist={r:distribution(r,patterns) for r in STATES}
    keys=set().union(*(d.keys() for d in dist.values()))
    keys.update((r,masks[j:]) for r,masks in list(keys) for j in range(1,len(masks)))
    index={k:i for i,k in enumerate(sorted(keys))}
    rules=[(masks[0],r if len(masks)==1 else None,
            index.get((r,masks[1:]))) for r,masks in sorted(keys)]
    mix={r:([(index[k],w) for k,w in d.items()],sum(d.values()))
         for r,d in dist.items()}
    # Once x >= 4096, assume the player immediately wins. This relaxation
    # can only decrease the estimated probability of a forced loss.
    F={x:dict.fromkeys(STATES,ZERO) for x in range(4096,4104,2)}
    P={x:[ZERO]*len(keys) for x in range(4096,4352,2)}
    for x in range(4094,2048,-2):
        row=[]
        cache={}
        for mask,nxt,tail in rules:
            if (x==4094 and mask&1) or (x==4092 and mask&2):
                val=LOSS
            elif nxt is not None:
                val=F[x+8][nxt]
            else:
                if tail not in cache:
                    cache[tail]=bonus([P[x+b][tail] for b in BONUSES],monotone)
                val=cache[tail]
            row.append(val)
        P[x]=row
        F[x]={r:tuple(sum(w*row[i][j] for i,w in items)//den for j in range(4))
              for r,(items,den) in mix.items()}
    print('flags',dict(patterns),'nondecreasing M',monotone)
    worst=min((F[x][r][0],x,r) for x in range(2050,2570,2) for r in STATES)
    print('minimum, x, r:',worst,'denominator:',S)
    print('loss at least %.12g, win at most %.12g, one in %.2f' %
          (worst[0]/S,1-worst[0]/S,S/worst[0]))
    return F

if __name__=='__main__':
    solve('--free' not in argv)
