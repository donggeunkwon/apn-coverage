from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
import json
import math

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data/qam/rare-manifest.json'
LIMIT = 2048
ACTIVE_LIMIT = LIMIT - 64
BASE = 396
COMPONENTS = ((400, 0), (399, 99), (398, 198))

def first_crossings():
    alive = [1]
    boundary = -1
    hits = []
    for n in range(1, ACTIVE_LIMIT + 1):
        alive = [(alive[j] if j < len(alive) else 0) + (alive[j-1] if j else 0)
                 for j in range(min(n, 20) + 1)]
        k = boundary + 1
        while k <= n and sum(pow(z, n-k) * pow(o, k) for z,o in COMPONENTS) >= 600*BASE**n:
            assert k < 20
            hits.append((n, k, alive[k]))
            alive[k] = 0
            boundary = k
            k += 1
    return hits

def exact_probability(q, hits):
    u, d = q.numerator, q.denominator
    numer = sum(count * u**k * (d-u)**(n-k) * d**(ACTIVE_LIMIT-n) for n,k,count in hits)
    with localcontext() as ctx:
        ctx.prec = 28
        return str(Decimal(numer) / Decimal(d**ACTIVE_LIMIT))

def main():
    data=json.loads(DATA.read_text(encoding='utf-8'))
    weights=data['counts']
    blind_sum=sum(weights[str(k)] for k in [0,9,18])
    assert blind_sum==17013 and data['rows']==194770
    coll=Fraction(2047,2**72)
    actual=Fraction(blind_sum,194770)-coll
    conservative=Fraction(34+2*2064,194770)-coll
    eps=Fraction(1,100)
    hits=first_crossings()
    floors=[Fraction(21368,10**6), Fraction(87349,10**6)]
    floors[1]=Fraction(math.floor(actual*10**6),10**6)
    assert conservative>floors[0] and actual>=floors[1]
    assert conservative >= 1-(1-eps)**2 and actual >= 1-(1-eps)**9
    g0=math.log(0.995/0.99)
    g1=math.log(0.005/0.01)
    critical=g0/(g0-g1)
    missing=34/194770
    q,x,n=.002,.005,6000
    kl=x*math.log(x/q)+(1-x)*math.log((1-x)/(1-q))
    growth=(1-x)*g0+x*g1
    assert n*growth>math.log(600)
    summary=dict(horizon=LIMIT,maximum_updates=ACTIVE_LIMIT,missing_reference_classes=[0,9,18],
        missing_reference_rows=blind_sum,missing_reference_fraction=blind_sum/194770,
        collision_upper=float(coll),generic_score_floor=float(conservative),
        actual_score_floor=float(actual),moment_bounds={'order2':1/200**2,'order9':1/200**9},
        all_looks_default_grid=[dict(score_floor=float(p),upper_crossing_probability=exact_probability(p,hits)) for p in floors],
        critical_score_rate=critical,missed_repeat_threshold=(critical-missing)/(1-missing),
        productive_phase=dict(q=q,x=x,active_draws=n,log_evidence_lower=n*growth,
            min_active=math.ceil(math.log(600)/growth),capital_threshold=math.log(600),
            failure_bound_given_opportunity_term=math.exp(-n*kl)))
    (HERE/'bounds.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
