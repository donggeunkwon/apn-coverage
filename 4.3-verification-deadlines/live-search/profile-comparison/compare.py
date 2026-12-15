import csv
from collections import Counter
import gzip
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE = HERE.parent
CENSUS = LIVE.parent / 'isolated-cpu'
LIMIT = 1_500_000_000


class Portfolio:
    def __init__(self):
        self.zeros = 0
        self.wealth = [1., 1., 1.]
        self.first = 0

    def update(self, t, y):
        if t > 32 and self.zeros >= 64:
            for i, a in enumerate((0., .0025, .005)):
                self.wealth[i] *= a / .01 if y else (1-a)/.99
        self.zeros = 0 if y else self.zeros+1
        if t % 16 == 0 and not self.first and sum(self.wealth) >= 600:
            self.first = t


def write(path, rows):
    with path.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(host):
    with (CENSUS/f'server{host}_pass1.csv').open() as f:
        profile={int(r['blind_index']):r for r in csv.DictReader(f)}
    with (LIVE/f'server{host}_endpoints.csv').open() as f:
        ends={(int(r['trial']),int(r['ms'])):r for r in csv.DictReader(f)
              if int(r['limit_ns'])==LIMIT}
    results,discordant=[],[]
    with gzip.open(LIVE/f'server{host}_draws.csv.gz','rt') as f:
        for (trial,ms), logs in groupby(csv.DictReader(f),lambda r:(int(r['trial']),int(r['ms']))):
            end=ends[trial,ms]
            archive,anchors=set(),set()
            frozen,live=Portfolio(),Portfolio()
            changes=Counter()
            n=int(end['draws'])
            for row in logs:
                t=int(row['t'])
                if t>n:
                    continue
                i=int(row['row'])
                ref=profile[i]
                repeated=i in archive
                assert repeated==(row['action']=='R')
                y=0
                if not repeated:
                    archive.add(i)
                    prediction=ref['status'] if int(ref['row_cpu_ns'])<=ms*1_000_000 else 'U'
                    observed='U' if row['action'] in ('D','U') else row['action']
                    assert observed in ('W','N','U')
                    if observed!=prediction:
                        changes[prediction,observed]+=1
                        discordant.append(dict(host=host,trial=trial,ms=ms,t=t,blind_index=i,
                            census=prediction,live=observed,original_live_action=row['action']))
                    if prediction=='W':
                        j=int(ref['ref_index'])
                        y=int(j not in anchors)
                        anchors.add(j)
                    else:
                        y=1
                frozen.update(t,y)
                live.update(t,int(row['y']))
            assert live.first==(n if end['reason']=='crossing' else 0)
            results.append(dict(host=host,trial=trial,ms=ms,admitted=n,first_calls=len(archive),
                discordant=sum(changes.values()),frozen_first=frozen.first,live_first=live.first))
    return results,discordant


def main():
    paths,mismatches=[],[]
    for host in (1,2):
        part,miss=compare(host)
        paths.extend(part)
        mismatches.extend(miss)
    assert len(paths)==128
    write(HERE/'paths.csv',paths)
    if mismatches:
        write(HERE/'disagreements.csv',mismatches)
    else:
        (HERE/'disagreements.csv').write_text('host,trial,ms,t,blind_index,census,live,original_live_action\n', encoding='utf8')
    summary=[]
    for tag in (1,2,'both'):
        for ms in (8,32):
            rs=[r for r in paths if r['ms']==ms and (tag=='both' or r['host']==tag)]
            miss=[r for r in mismatches if r['ms']==ms and (tag=='both' or r['host']==tag)]
            summary.append(dict(host=tag,ms=ms,campaigns=len(rs),first_calls=sum(r['first_calls'] for r in rs),
                discordant=len(miss),unique_discordant=len({r['blind_index'] for r in miss}),
                predicted_W_live_U=sum(r['census']=='W' and r['live']=='U' for r in miss),
                predicted_U_live_W=sum(r['census']=='U' and r['live']=='W' for r in miss),
                frozen_crossed=sum(bool(r['frozen_first']) for r in rs),live_crossed=sum(bool(r['live_first']) for r in rs),
                both_crossed=sum(bool(r['frozen_first'] and r['live_first']) for r in rs),
                different_first_time=sum(r['live_first']!=r['frozen_first'] for r in rs)))
    write(HERE/'summary.csv',summary)
    for r in summary[-2:]:
        print(r)


if __name__=='__main__':
    main()
