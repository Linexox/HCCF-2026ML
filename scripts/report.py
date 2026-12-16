"""Build a self-contained offline report using one seed and the saved training logs."""
import argparse
import csv
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--out',type=Path,default=Path('log/course/runs'))
p.add_argument('--seed',type=int,default=0)
args=p.parse_args()
runs={}
for file in args.out.glob(f'*/*/seed{args.seed}/result.json'):
    r=json.loads(file.read_text())
    with (file.parent/'epochs.csv').open() as f:
        r['curve']=[float(x['NDCG@20']) for x in csv.DictReader(f)]
    runs.setdefault(r['dataset'],{})[r['tag']]=r
for ds in ('grocery','ml1m'):
    assert all(k in runs[ds] for k in ('HCCF','LightGCN','BPRMF','BUIR','NeuMF','DirectAU')), 'Incomplete comparison'
template=Path(__file__).with_name('report.html').read_text()
(args.out/f'report-{args.seed}.html').write_text(template.replace('__RUNS__',json.dumps(runs)).replace('__SEED__',str(args.seed)))
