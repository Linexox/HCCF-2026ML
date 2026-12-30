"""Run from the project root after training HCCF and SemHCCF on both datasets.

    PYTHONPATH=src python scripts/measure_fig1.py --out log/course/runs_all > docs/results/fig1.json

Uses the best seed-0 checkpoints, with graph dropout disabled. Ratios compare
the layer's two actual addends, so the SemHCCF branch includes hyper_weight.
Cosine averages cover all distinct user pairs, without sampling.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from course import BaseReader, HCCFRunner, MODELS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cosine_mean(features):
    # Sum over unordered distinct pairs by expanding ||sum of unit vectors||^2.
    norm = features.norm(dim=1)
    unit = F.normalize(features[norm > 1e-6].double(), dim=1)
    n = len(unit)
    numerator = unit.sum(dim=0).square().sum() - unit.square().sum()
    return float(numerator / (n * (n - 1))), n


@torch.no_grad()
def diagnose(root):
    measurements = {}
    for dataset in ('grocery', 'ml1m'):
        rows = {}
        corpus = None
        for tag in ('HCCF', 'SemHCCF'):
            folder = root / dataset / tag / 'seed0'
            cfg = json.loads((folder / 'config.json').read_text())
            args = argparse.Namespace(**cfg)
            args.device = torch.device('cpu')
            data = Path(args.path) / args.dataset
            for part, expected in cfg['checksums'].items():
                assert sha(data / (part + '.csv')) == expected
            if corpus is None:
                corpus = BaseReader(args)
            model = MODELS[args.model](args, corpus).eval()
            weights = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
            model.load_state_dict(weights, strict=True)
            result = json.loads((folder / 'result.json').read_text())
            ds = model.Dataset(model, corpus, 'test')
            scores = HCCFRunner(args).evaluate(ds, [10,20], ['HR','RECALL','NDCG'])
            delta = {k: float(v-result['test'][k]) for k, v in scores.items()}
            if any(abs(v) > 1e-6 for v in delta.values()):
                raise ValueError(f'Checkpoint metrics mismatch in {folder}: {delta}')
            # The flag controls retention of branch tensors in _encode, never the updates.
            original = model._encode(1.0)[0]
            ssl = model.ssl_reg
            model.ssl_reg = ssl or 1.
            encoded, gcn, hyper = model._encode(1.0)
            model.ssl_reg = ssl
            torch.testing.assert_close(encoded, original, atol=0, rtol=0)
            assert len(gcn) == len(hyper) == 2
            # Exclude both padding IDs from averages.
            real = torch.ones(len(encoded), dtype=torch.bool)
            real[0] = real[model.user_num] = False
            graph = []
            for actual_g, actual_h in zip(gcn, hyper):
                g = float(actual_g[real].double().norm(dim=-1).mean())
                h = float(actual_h[real].double().norm(dim=-1).mean())
                graph.append(dict(gcn=g, hyper=h, ratio=h/g))
            rows[tag] = dict(epoch=result['best_epoch'], weights_sha256=sha(folder / 'best.pt'),
                n_nodes=int(real.sum()), test_ndcg20=float(scores['NDCG@20']),
                test_metric_deltas=delta, layers=graph)
            if tag == 'SemHCCF':
                sem_path = data / 'item_sem_emb.npy'
                items = torch.tensor(np.load(sem_path, allow_pickle=False), dtype=torch.float32)
                items[0].zero_()
                raw = model._user_prior(items, corpus.train_clicked_set)
                before, n = cosine_mean(raw[1:])
                after, m = cosine_mean(model.user_sem_emb[1:])
                assert n == m
                rows['semantic'] = dict(sem_sha256=sha(sem_path), n_users=n, n_pairs=n*(n-1)//2,
                    raw=before, centered=after)
        measurements[dataset] = rows
    return measurements


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('log/course/runs_all'))
    print(json.dumps(diagnose(p.parse_args().out), indent=2))

