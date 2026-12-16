# -*- coding: UTF-8 -*-

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.general.HCCF import HCCF


class SemHCCF(HCCF):
	"""HCCF with separate degree-normalized structural and semantic hypergraphs."""

	extra_log_args = [
		'emb_size', 'n_layers', 'hyper_num', 'ssl_reg', 'sem_reg', 'use_sem_align', 'use_sem_hyper'
	]

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--sem_emb_path', type=str, default='',
							help='Item features in item ID order (default: <path>/<dataset>/item_sem_emb.npy).')
		parser.add_argument('--hyper_weight', type=float, default=0.2, help='Structural hypergraph message scale.')
		parser.add_argument('--hyper_temp', type=float, default=0.2, help='Cosine routing temperature for both graphs.')
		parser.add_argument('--sem_reg', type=float, default=0.1, help='Weight of semantic alignment.')
		parser.add_argument('--sem_temp', type=float, default=0.2, help='Legacy option; unused by cosine reconstruction.')
		parser.add_argument('--sem_hyper_weight', type=float, default=0.2, help='Semantic hypergraph message scale.')
		parser.add_argument('--sem_dropout', type=float, default=0.2, help='Dropout in the semantic heads.')
		parser.add_argument('--use_sem_align', type=int, choices=(0, 1), default=1, help='Reconstruct frozen semantic targets.')
		parser.add_argument('--use_sem_hyper', type=int, choices=(0, 1), default=1, help='Route nodes by semantic similarity.')
		parser.add_argument('--sem_init', type=int, choices=(0, 1), default=0, help='Add a semantic residual to ego embeddings.')
		parser.add_argument('--sem_init_weight', type=float, default=0.1, help='Semantic residual relative to ego norm.')
		parser.add_argument('--use_sem_eval', type=int, choices=(0, 1), default=1,
							help='Enable final semantic fusion for both training and ranking.')
		parser.add_argument('--sem_fusion_weight', type=float, default=0.1,
							help='Final semantic residual relative to each pooled node norm.')
		return HCCF.parse_model_args(parser)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.hyper_weight = args.hyper_weight
		self.hyper_temp = args.hyper_temp
		self.sem_reg = args.sem_reg
		self.sem_hyper_weight = args.sem_hyper_weight
		self.use_sem_align = args.use_sem_align
		self.use_sem_hyper = args.use_sem_hyper
		self.sem_init = args.sem_init
		self.sem_init_weight = args.sem_init_weight
		self.use_sem_eval = args.use_sem_eval
		self.sem_fusion_weight = args.sem_fusion_weight
		if self.temp <= 0 or self.hyper_temp <= 0:
			raise ValueError('temp and hyper_temp must be positive')
		if not (self.use_sem_align or self._use_projection):
			return  # Norm-HCCF needs neither a semantic file nor semantic heads.

		path = args.sem_emb_path or os.path.join(args.path, args.dataset, 'item_sem_emb.npy')
		features = np.load(path, allow_pickle=False)
		if features.ndim != 2 or features.shape[0] != self.item_num or not features.shape[1]:
			raise ValueError(f'{path}: expected [{self.item_num}, sem_dim] item features, got {features.shape}')
		items = torch.as_tensor(features, dtype=torch.float32)
		# Remove the shared catalog direction before pooling clicks. Padding is not a catalog item.
		items[0].zero_()
		catalog = items[1:]
		catalog.sub_(catalog.mean(dim=0))
		F.normalize(catalog, dim=1, out=catalog)
		users = self._user_prior(items, corpus.train_clicked_set)
		# Rebuild from the current training split, never restore priors from a checkpoint.
		self.register_buffer('item_sem_emb', items, persistent=False)
		self.register_buffer('user_sem_emb', users, persistent=False)
		if self._use_projection:
			self.sem_projector = nn.Sequential(
				nn.Linear(items.size(1), 2 * self.emb_size), nn.SiLU(), nn.Dropout(args.sem_dropout),
				nn.Linear(2 * self.emb_size, self.emb_size), nn.LayerNorm(self.emb_size),
			)
		if self.use_sem_hyper:
			self.sem_user_hyper = nn.Parameter(nn.init.xavier_uniform_(torch.empty_like(self.user_hyper)))
			self.sem_item_hyper = nn.Parameter(nn.init.xavier_uniform_(torch.empty_like(self.item_hyper)))
		if self.use_sem_align:
			self.sem_reconstructor = nn.Sequential(
				nn.Linear(self.emb_size, 2 * self.emb_size), nn.SiLU(), nn.Dropout(args.sem_dropout),
				nn.Linear(2 * self.emb_size, items.size(1)),
			)

	def _user_prior(self, items, train_clicked_set):
		"""Pool normalized train clicks without materializing a feature vector per interaction."""
		indices, offsets = [], [0]  # User 0 is always an empty bag.
		for user in range(1, self.user_num):
			offsets.append(len(indices))
			indices.extend(train_clicked_set.get(user, ()))
		# Empty bags (including missing user IDs) produce zero vectors.
		means = F.embedding_bag(torch.tensor(indices, dtype=torch.long), items,
								torch.tensor(offsets), mode='mean')
		return F.normalize(means)

	@property
	def _use_fusion(self):
		return self.use_sem_eval and self.sem_fusion_weight > 0

	@property
	def _use_projection(self):
		return self.use_sem_hyper or self.sem_init or self._use_fusion

	@staticmethod
	def _normalized_incidence(nodes, hyperedges, tau):
		"""Row-stochastic routing with symmetric hyperedge degree normalization."""
		logits = F.normalize(nodes) @ F.normalize(hyperedges, dim=0)
		routing = F.softmax(logits / tau, dim=-1)
		# H H.T is symmetric and row-stochastic (sub-stochastic for clamped edges).
		return routing * routing.sum(dim=0).clamp_min(1e-8).rsqrt()

	@staticmethod
	def _fuse(embeds, direction, weight):
		scale = embeds.detach().norm(dim=1, keepdim=True)
		return torch.addcmul(embeds, scale, direction, value=weight)

	def _hyper_message(self, current, incidence):
		users, items = incidence
		return torch.cat([self._hgnn(users, current[:self.user_num]),
						  self._hgnn(items, current[self.user_num:])])

	def _encode(self, keep_rate):
		ego = torch.cat([self.user_emb, self.item_emb])
		if self._use_projection:
			sem_users = self.sem_projector(self.user_sem_emb)
			sem_items = self.sem_projector(self.item_sem_emb)
			if self.sem_init or self._use_fusion:
				direction = F.normalize(torch.cat([sem_users, sem_items]))
			if self.sem_init:
				ego = self._fuse(ego, direction, self.sem_init_weight)

		# Route once per encoding. Keep incidence intact: inverted dropout would break its norm bound.
		structural = (
			self._normalized_incidence(ego[:self.user_num], self.user_hyper, self.hyper_temp),
			self._normalized_incidence(ego[self.user_num:], self.item_hyper, self.hyper_temp),
		)
		if self.use_sem_hyper:
			semantic = (
				self._normalized_incidence(sem_users, self.sem_user_hyper, self.hyper_temp),
				self._normalized_incidence(sem_items, self.sem_item_hyper, self.hyper_temp),
			)

		all_embeds, gcn_embeds, hyper_embeds = [ego], [], []
		for _ in range(self.n_layers):
			current = all_embeds[-1]
			adj = self._drop_edges(self.adj, keep_rate) if self.training else self.adj
			gcn = torch.sparse.mm(adj, current)
			hyper = self.hyper_weight * self._hyper_message(current, structural)
			if self.use_sem_hyper:
				hyper = torch.add(hyper, self._hyper_message(current, semantic), alpha=self.sem_hyper_weight)
			gcn_embeds.append(gcn)
			hyper_embeds.append(hyper)
			all_embeds.append(gcn + hyper)

		pooled = torch.stack(all_embeds, dim=1).mean(dim=1)
		if self._use_fusion:
			pooled = self._fuse(pooled, direction, self.sem_fusion_weight)
		return pooled, gcn_embeds, hyper_embeds

	def _contrast(self, embeds1, embeds2, nodes):
		"""Graph-to-hypergraph InfoNCE on unique batch nodes, without explicit exponentials."""
		logits = F.normalize(embeds1[nodes]) @ F.normalize(embeds2[nodes]).T / self.temp
		return F.cross_entropy(logits, torch.arange(len(nodes), device=logits.device))

	def _alignment(self, collaborative, features, nodes):
		"""Reconstruct each node's semantic target without treating other nodes as negatives."""
		valid_nodes = nodes[features[nodes].norm(dim=-1) > 1e-6]
		if valid_nodes.numel() == 0:
			return collaborative.new_tensor(0.0)
		pred = self.sem_reconstructor(collaborative[valid_nodes])
		return (1.0 - F.cosine_similarity(pred, features[valid_nodes], dim=-1)).mean()

	def loss(self, out_dict):
		loss = super().loss(out_dict)
		if not self.use_sem_align:
			return loss
		embeds = out_dict['embeds']
		user_loss = self._alignment(embeds[:self.user_num], self.user_sem_emb, out_dict['users'])
		item_loss = self._alignment(embeds[self.user_num:], self.item_sem_emb, out_dict['items'])
		return loss + self.sem_reg * (user_loss + item_loss)
