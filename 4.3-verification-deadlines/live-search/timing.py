import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

HERE=Path(__file__).resolve().parent


def read(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='ascii',newline='') as f:
        return list(csv.DictReader(f))


def main():
    counts=defaultdict(list)
    for host in (1,2):
        runs=defaultdict(list)
        for r in read(HERE/f'server{host}_draws.csv.gz'):
            runs[int(r['trial']),int(r['ms'])].append(r)
        for e in read(HERE/f'server{host}_endpoints.csv'):
            trial,ms,limit=(int(e[k]) for k in ('trial','ms','limit_ns'))
            logs=runs[trial,ms]
            n=int(e['draws'])
            prefix=logs[:n]
            attempted=logs[:n+int(e['reason']=='cpu')]
            actions=Counter(r['action'] for r in prefix)
            work=[int(r['work_ns']) for r in attempted if r['action']!='R']
            tails=[max(0,d-ms*10**6) for d in work]
            metrics=dict(solver_calls=len(work),W=actions['W'],D=actions['D'],N=actions['N'],
                         U=actions['U'],duplicates=actions['R'],draws=n,
                         candidate_work_ms=sum(work)/1e6,index_ms=int(e['index_ns'])/1e6,
                         num_over_candidate_deadline=sum(x>0 for x in tails),
                         mean_deadline_tail_per_call_ms=sum(tails)/max(1,len(work))/1e6,
                         max_candidate_overrun_ms=max(tails,default=0)/1e6,
                         total_overrun_ms=max(0,int(e['actual_ns'])-int(e['charged_ns']))/1e6,
                         actual_cpu_ms=int(e['actual_ns'])/1e6,charged_cpu_ms=int(e['charged_ns'])/1e6)
            assert metrics['candidate_work_ms']+metrics['index_ms']<=metrics['actual_cpu_ms']
            counts[host,ms,limit].append(metrics)
            counts['both',ms,limit].append(metrics)
    rows=[]
    for (host,ms,limit),rs in counts.items():
        row=dict(host=host,ms=ms,campaign_ms=limit/1e6,n=len(rs))
        for k in rs[0]:
            row['mean_'+k]=mean(r[k] for r in rs)
        row['worst_candidate_overrun_ms']=max(r['max_candidate_overrun_ms'] for r in rs)
        row['worst_global_overrun_ms']=max(r['total_overrun_ms'] for r in rs)
        rows.append(row)
    with (HERE/'timing.csv').open('w',encoding='ascii',newline='') as f:
        wr=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
    print(json.dumps([r for r in rows if r['host']=='both' and r['campaign_ms']==1500],indent=2))


if __name__=='__main__':
    main()
