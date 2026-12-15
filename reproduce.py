import csv
import gzip
import importlib.util
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QAM = ROOT / 'data/qam'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8', newline='') as handle:
        return list(csv.DictReader(handle))


def require(condition, message):
    if not condition:
        raise SystemExit(f'FAILED: {message}')


def remaining_mass():
    data = ROOT / '4.1-remaining-mass/table3-replay'
    script = load('table3_replay', data / 'replay.py')
    manifest = json.loads((QAM / 'rare-manifest.json').read_bytes())
    labels = (QAM / 'rare/oracle.u8').read_bytes()
    counts = Counter(labels)
    require(counts == {int(k): v for k, v in manifest['counts'].items()}, 'class counts of the rare law')
    weak = json.loads((QAM / 'weak-buckets.json').read_bytes())['image_cardinality_by_class_id']
    source = {(r['host'], int(r['trial']), r['method'], int(r['cap_ns']), int(r['closure_allowed'])): r
              for r in rows(ROOT / '4.1-remaining-mass/campaigns/campaign_scores.csv.gz')}
    known = json.loads((data / 'verification.json').read_bytes())
    errors, replayed, records = [], [], 0
    for host in script.HOSTS:
        audit, members = Counter(), {}
        replayed.extend(script.read_host(host, (labels, counts, weak), source, audit, errors, members))
        require(members == known['archived_members'][host] and dict(audit) == known['checks'][host], host)
        records += audit['records']
    require(len(source) == 18432 and records == 4136472 and len(errors) == 1, 'trace design')
    totals, masses, gates, contrasts = script.aggregates(replayed)
    script.original_table_check(totals)
    for name, output in (('campaigns.csv.gz', replayed), ('stop_counts.csv', totals), ('mass_counts.csv', masses),
                         ('gate_counts.csv', gates), ('gate_off_transitions.csv', contrasts),
                         ('policy_pairs.csv', script.policy_pairs(replayed))):
        script.write_csv(data / name, output)
    print(f'Table 3: replayed {records:,} draws and {len(replayed):,} campaigns; outputs in {data}')


def controls():
    out = ROOT / '3-controls/controls'
    inputs = ROOT / 'build/controls-input'
    (inputs / 'input').mkdir(parents=True, exist_ok=True)
    for path in (ROOT / '3-controls/witnesses/check_direct.py', ROOT / '3-controls/witnesses/composed.csv',
                 ROOT / '3-controls/invariant-match/anchor-certificate.csv'):
        shutil.copyfile(path, inputs / path.name)
    shutil.copyfile(ROOT / 'data/kuznetsov/apn_all.json', inputs / 'input/apn_all.json')
    subprocess.run([sys.executable, '-B', str(out / 'run_controls.py'), str(inputs), str(out)], check=True)


def complete_anchors_inputs(jobs):
    prepare = load('complete_anchors_prepare', ROOT / '4.4-fresh-coordinates/complete-anchors/prepare.py')
    ref, weights = prepare.source_data()
    table6 = json.loads((ROOT / '4.4-fresh-coordinates/reference-policies/input_manifest.json').read_text(encoding='ascii'))
    common = prepare.common_files(ref, table6)
    for host in (1, 2):
        folder = jobs / f'host{host}'
        folder.mkdir(parents=True, exist_ok=True)
        files = dict(common)
        for trial in range(8):
            classes, arms = prepare.make(host, trial, ref, weights)
            files.update({f'{name}-{trial}.bin': table.tobytes() for name, table in zip(prepare.ARM, arms)})
            (jobs / f'oracle-{host}-{trial}.bin').write_bytes(classes.tobytes())
        for name, data in files.items():
            (folder / name).write_bytes(data)


def score(folder, regenerate):
    scorer = load(folder.replace('/', '_').replace('-', '_').replace('.', '_') + '_score',
                  ROOT / folder / 'independent-score/score.py')
    regenerate(scorer.JOBS)
    scorer.main()


def prepared(folder):
    return lambda jobs: load(folder.replace('/', '_').replace('-', '_').replace('.', '_') + '_prepare',
                             ROOT / folder / 'prepare.py').build(jobs)


COMMANDS = {
    'remaining-mass': remaining_mass,
    'controls': controls,
    'complete-anchors': lambda: score('4.4-fresh-coordinates/complete-anchors', complete_anchors_inputs),
    'gold-collision': lambda: score('4.5-spectral-collision/gold-collision',
                                    prepared('4.5-spectral-collision/gold-collision')),
    'trim-stopping': lambda: score('4.6-other-class-laws/trim-generator/stopping',
                                   prepared('4.6-other-class-laws/trim-generator/stopping')),
}

if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit("usage: python -B reproduce.py {" + ",".join(COMMANDS) + "}")
    COMMANDS[sys.argv[1]]()
