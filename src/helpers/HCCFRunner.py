"""Shared full-ranking protocol for HCCF and general CF baselines."""
import csv
import numpy as np
import torch

from helpers.BaseRunner import BaseRunner


class HCCFRunner(BaseRunner):
    @staticmethod
    def parse_runner_args(parser):
        BaseRunner.parse_runner_args(parser)
        parser.set_defaults(batch_size=4096, epoch=100, metric='NDCG,RECALL,HR', topk='20,10')
        return parser

    def fit(self, dataset, epoch=-1):
        # These models score candidates independently. Keep the positive first so
        # the HCCF contrastive term can select positives, as in the authors' code.
        model = dataset.model
        model.train()
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)
        if not hasattr(dataset, '_pairs'):
            device = model.device
            users = torch.as_tensor(dataset.data['user_id'], device=device)
            items = torch.as_tensor(dataset.data['item_id'], device=device)
            n = dataset.corpus.n_items
            # Sorted IDs allow exact rejection sampling without a dense user x item mask.
            pairs = torch.unique(users*n + items, sorted=True)
            if model.num_neg and torch.bincount(pairs // n).max() >= n-1:
                raise ValueError("A training user has no negative candidates")
            dataset._pairs = users, items, pairs
        users, items, pairs = dataset._pairs
        n = dataset.corpus.n_items
        device = users.device
        gen = getattr(self, 'sampler', None)
        negatives = torch.randint(1, n, (len(users), model.num_neg), device=device, generator=gen)
        rows = torch.arange(len(users), device=device).repeat_interleave(model.num_neg)
        flat = negatives.flatten()
        remaining = torch.arange(len(flat), device=device)
        while remaining.numel():
            keys = users[rows[remaining]] * n + flat[remaining]
            idx = torch.searchsorted(pairs, keys).clamp_max(len(pairs)-1)
            remaining = remaining[pairs[idx] == keys]
            flat[remaining] = torch.randint(1, n, remaining.shape, device=device, generator=gen)
        candidates = torch.cat((items[:, None], negatives), 1)
        losses = []
        for ids in torch.randperm(len(users), device=device, generator=gen).split(self.batch_size):
            batch = dict(user_id=users[ids], item_id=candidates[ids], phase='train', batch_size=len(ids))
            model.optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model(batch))
            loss.backward()
            model.optimizer.step()
            if hasattr(model, 'after_optimizer_step'):
                model.after_optimizer_step()
            losses.append(loss.detach())
        return torch.stack(losses).mean().item()

    @staticmethod
    def _index(dataset):
        if not hasattr(dataset, '_ranking'):
            by_user = {}
            for u, i in zip(dataset.data['user_id'], dataset.data['item_id']):
                by_user.setdefault(u, set()).add(i)
            users = sorted(by_user)
            if not users:
                raise ValueError('Empty evaluation split')
            excluded = [dataset.corpus.train_clicked_set[u] for u in users]
            if any(by_user[u] & clicked for u, clicked in zip(users, excluded)):
                raise ValueError('Held-out positives overlap training data')
            counts = np.array([len(x) for x in excluded])
            rows = np.repeat(np.arange(len(users)), counts)
            cols = [i for clicked in excluded for i in clicked]
            device = dataset.model.device
            dataset._ranking = (np.array(users), [by_user[u] for u in users],
                                np.r_[0, counts.cumsum()],
                                torch.as_tensor(rows, device=device, dtype=torch.long),
                                torch.as_tensor(cols, device=device, dtype=torch.long))
        return dataset._ranking

    @torch.no_grad()
    def rank(self, dataset, k):
        model = dataset.model
        model.eval()
        if hasattr(model, 'full_scorer'):
            score = model.full_scorer()
        else:
            u_emb, i_emb = model.get_embeddings()

            def score(batch):
                return u_emb[batch] @ i_emb.T
        users, positives, offsets, rows, cols = self._index(dataset)
        indices = torch.as_tensor(users, device=model.device)
        values, ids = [], []
        for start in range(0, len(users), self.eval_batch_size):
            stop = min(len(users), start + self.eval_batch_size)
            scores = score(indices[start:stop])
            scores[:, 0] = -torch.inf  # ReChorus reserves id 0
            mask = slice(offsets[start], offsets[stop])
            scores[rows[mask] - start, cols[mask]] = -torch.inf
            vals, top = scores.topk(min(k, scores.shape[1]-1))
            values.append(vals)
            ids.append(top.masked_fill(vals == -torch.inf, 0))
        return users, positives, torch.cat(ids).cpu().numpy(), torch.cat(values).cpu().numpy()

    def evaluate(self, dataset, topks, metrics):
        if set(metrics) - {'NDCG','HR','RECALL'}:
            raise ValueError(f'Unknown ranking metrics: {metrics}')
        _, positives, top, scores = self.rank(dataset, max(topks))
        if not np.isfinite(scores[top != 0]).all():
            raise FloatingPointError('Invalid prediction')
        hits = np.array([[i in truth for i in row] for row, truth in zip(top, positives)])
        sizes = np.array([len(p) for p in positives])
        weights = 1 / np.log2(np.arange(top.shape[1]) + 2)
        ideal = weights.cumsum()
        results = {}
        for k in topks:
            count = hits[:, :k].sum(axis=1)
            dcg = (hits[:, :k] * weights[:k]).sum(axis=1)
            values = {'HR': (count > 0).mean(), 'RECALL': (count / sizes).mean(),
                      'NDCG': (dcg / ideal[np.minimum(sizes, min(k, len(ideal))) - 1]).mean()}
            for metric in metrics:
                results[f'{metric}@{k}'] = float(values[metric])
        return results

    def export(self, dataset, path, topk=20, sep='\t'):
        users, _, ids, values = self.rank(dataset, topk)
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f, delimiter=sep)
            writer.writerow(['user_id', 'rec_items', 'rec_predictions'])
            for u, row, scores in zip(users, ids, values):
                writer.writerow([u, row[row != 0].tolist(), scores[row != 0].tolist()])
