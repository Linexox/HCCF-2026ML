"""Paired percentile bootstrap over test users. Weights and training seed stay fixed."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from verify_results import read_data


BASELINES=('BPRMF','LightGCN','BUIR','NeuMF','DirectAU')


def per_user(path):
    cfg=json.loads((path/'config.json').read_text())
    truth,_=read_data(Path(cfg['path'])/cfg['dataset']/'test.csv')
    order=sorted(truth)
    by_user={}
    with (path/'top20.tsv').open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            by_user[int(row['user_id'])]=json.loads(row['rec_items'])
    hits=np.array([[item in truth[u] for item in by_user[u]] for u in order])
    sizes=np.array([len(truth[u]) for u in order])
    disc=1/np.log2(np.arange(2,22))
    scores=np.column_stack([hits.sum(1)/sizes,(hits@disc)/disc.cumsum()[np.minimum(20,sizes)-1]])
    return order,scores


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('log/course/runs'))
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--datasets',nargs='+',default=['grocery','ml1m'])
    p.add_argument('--target',default='HCCF')
    p.add_argument('--baselines',nargs='+',default=list(BASELINES))
    p.add_argument('--out_name',default='')
    a=p.parse_args()
    rows=[]
    for dataset in a.datasets:
        root=a.out/dataset
        users,scores=per_user(root/a.target/f'seed{a.seed}')
        differences=[]
        for tag in a.baselines:
            others,base=per_user(root/tag/f'seed{a.seed}')
            if users!=others:
                raise ValueError('Mismatched user populations')
            differences.append(scores-base)
        delta=np.column_stack(differences)
        rng=np.random.default_rng(2026)
        # Each bootstrap draw samples entire users, paired across all models and metrics.
        samples=[]
        for _ in range(100):
            ids=rng.integers(len(users),size=(50,len(users)))
            samples.append(delta[ids].mean(axis=1))
        low,high=np.quantile(np.concatenate(samples),[.025,.975],axis=0)
        for i,mean in enumerate(delta.mean(axis=0)):
            rows.append([dataset,a.seed,len(users),a.baselines[i//2],
                         ('Recall@20','NDCG@20')[i%2],mean,low[i],high[i]])
    out_file=a.out/(a.out_name or f'paired-{a.seed}.csv')
    with out_file.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['dataset','seed','users','baseline','metric',f'{a.target}_minus_baseline','p2.5','p97.5'])
        w.writerows(rows)
