# -*- coding: UTF-8 -*-

import numpy as np
import torch

from helpers.BaseRunner import BaseRunner


class HCCFRunner(BaseRunner):
	"""Use ReChorus sampled ranking when available, otherwise stream rankings per user."""

	@torch.no_grad()
	def evaluate(self, dataset, topks, metrics):
		model = dataset.model
		if 'neg_items' in dataset.data and not model.test_all:
			return super().evaluate(dataset, topks, metrics)

		model.eval()
		user_embeds, item_embeds = model.get_embeddings()
		users = np.asarray(dataset.data['user_id'])
		items = np.asarray(dataset.data['item_id'])
		order = np.argsort(users, kind='stable')
		users, items = users[order], items[order]
		unique_users, starts = np.unique(users, return_index=True)
		ends = np.append(starts[1:], len(users))
		max_k = min(max(topks), len(item_embeds))
		results = {'{}@{}'.format(metric, k): 0.0 for k in topks for metric in metrics}

		for user, start, end in zip(unique_users, starts, ends):
			scores = item_embeds @ user_embeds[user]
			scores[list(dataset.corpus.train_clicked_set[user])] = -float('inf')
			top_items = torch.topk(scores, max_k).indices.cpu().numpy()
			positives = items[start:end]
			for k in topks:
				hits = np.isin(top_items[:k], positives)
				if 'HR' in metrics:
					results['HR@{}'.format(k)] += float(hits.any())
				if 'RECALL' in metrics:
					results['RECALL@{}'.format(k)] += hits.sum() / len(positives)
				if 'NDCG' in metrics:
					dcg = np.reciprocal(np.log2(np.flatnonzero(hits) + 2)).sum()
					idcg = np.reciprocal(np.log2(np.arange(min(len(positives), k)) + 2)).sum()
					results['NDCG@{}'.format(k)] += dcg / idcg

		return {key: value / len(unique_users) for key, value in results.items()}
