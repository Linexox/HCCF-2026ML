"""Validate each result against data hashes, early stopping and the exported recommendations."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(None)
def read_data(path):
    data = defaultdict(set)
    with path.open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            data[int(row['user_id'])].add(int(row['item_id']))
    return data, hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder):
    cfg = json.loads((folder/'config.json').read_text())
    result = json.loads((folder/'result.json').read_text())
    require((folder/'best.pt').stat().st_size > 0,'Missing weights')
    data = {}
    for part, sha in cfg['checksums'].items():
        data[part], actual = read_data(Path(cfg['path'])/cfg['dataset']/(part+'.csv'))
        require(actual==sha, f'{part} hash mismatch')
    with (folder/'epochs.csv').open() as f:
        history = list(csv.DictReader(f))
    require(len(history)==result['epochs'], 'Missing epochs')
    metric = cfg['main_metric']
    best = max(history, key=lambda row: float(row[metric]))
    require(int(best['epoch'])==result['best_epoch'],'Wrong checkpoint epoch')
    require(math.isclose(float(best[metric]),result['dev'][metric],abs_tol=1e-6),'Dev mismatch')
    seen = set()
    totals = defaultdict(float)
    universe = set().union(*(set().union(*x.values()) for x in data.values()))
    with (folder/'top20.tsv').open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            u = int(r['user_id'])
            require(u in data['test'] and u not in seen, f'Unexpected user {u}')
            seen.add(u)
            truth = data['test'][u]
            items = json.loads(r['rec_items'])
            scores = json.loads(r['rec_predictions'])
            require(len(set(items))==len(items)==len(scores)==20,'Invalid top-20')
            require(set(items)<=universe and not data['train'][u].intersection(items),'Invalid candidates')
            require(all(map(math.isfinite,scores)) and scores==sorted(scores,reverse=True),'Bad scores')
            for k in [10,20]:
                matches = [i+1 for i,item in enumerate(items[:k]) if item in truth]
                totals[f'HR@{k}'] += bool(matches)
                totals[f'RECALL@{k}'] += len(matches)/len(truth)
                gain = sum(1/math.log2(1+r) for r in matches)
                ideal = sum(1/math.log2(2+i) for i in range(min(k,len(truth))))
                totals[f'NDCG@{k}'] += gain/ideal
    require(seen==set(data['test']), 'User coverage mismatch')
    for key, value in totals.items():
        require(math.isclose(value/len(seen), result['test'][key], abs_tol=1e-12, rel_tol=0),key)
    print('OK',folder,'users',len(seen))
    return {k:result[k] for k in ['dataset','tag','seed','best_epoch','epochs']} | {
        'dev_NDCG@20':result['dev']['NDCG@20'], **{'test_'+k:v for k,v in result['test'].items()}}


def replay(folders):
    """Load checkpoints in a fresh process and compare test metrics with result.json."""
    import sys
    from argparse import Namespace
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
    import torch
    from course import BaseReader, HCCFRunner, MODELS

    corpus = None
    previous = None
    for folder in folders:
        cfg = json.loads((folder/'config.json').read_text())
        report = json.loads((folder/'result.json').read_text())
        args = Namespace(**cfg)
        args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if previous != (args.path,args.dataset):
            corpus = BaseReader(args)
            previous = args.path,args.dataset
        model = MODELS[args.model](args, corpus).to(args.device)
        weights = torch.load(folder/'best.pt',map_location=args.device,weights_only=True)
        model.load_state_dict(weights)
        ds = model.Dataset(model,corpus,'test')
        # Compare optimized full-ranking scores against the unmodified ReChorus
        # forward pass for 16 held-out users across every real item.
        if args.model in ('NeuMF', 'DirectAU', 'BUIR'):
            model.eval()
            with torch.no_grad():
                sample = sorted(set(ds.data['user_id']))[:16]
                ids = torch.tensor(sample, device=args.device)
                items = torch.arange(1,corpus.n_items,device=args.device).expand(len(ids),-1)
                native = model(dict(user_id=ids,item_id=items,batch_size=len(ids),phase='test'))['prediction']
                if hasattr(model,'full_scorer'):
                    fast = model.full_scorer()(ids)[:,1:]
                else:
                    u,i = model.get_embeddings()
                    fast = u[ids] @ i[1:].T
                torch.testing.assert_close(fast, native, atol=1e-5, rtol=1e-5)
                print('SCORES OK',folder,fast.numel(), 'pairs; max error', (fast-native).abs().max().item())
        test = HCCFRunner(args).evaluate(ds,[10,20],['HR','RECALL','NDCG'])
        for key,value in test.items():
            require(math.isclose(report['test'][key],value,abs_tol=1e-6), f'{folder}: replay mismatch {key}')
        print('CHECKPOINT OK', folder,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('log/course/runs'))
    p.add_argument('--expect',type=int)
    p.add_argument('--replay',action='store_true',help='Also load each checkpoint and repeat test ranking')
    args=p.parse_args()
    folders=[f.parent for f in sorted(args.out.glob('*/*/seed*/result.json'))]
    rows=[verify(folder) for folder in folders]
    require(rows and (args.expect is None or len(rows)==args.expect),f'Found {len(rows)} results')
    if args.replay:
        replay(folders)
    with (args.out/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
