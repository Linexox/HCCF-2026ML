# -*- coding: UTF-8 -*-

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel


class HCCF(GeneralModel):
	reader = 'BaseReader'
	runner = 'HCCFRunner'
	extra_log_args = ['emb_size', 'n_layers', 'hyper_num', 'keep_rate', 'temp', 'ssl_reg']

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--emb_size', type=int, default=32,
							help='Size of embedding vectors.')
		parser.add_argument('--n_layers', type=int, default=2,
							help='Number of GCN/HGNN layers.')
		parser.add_argument('--hyper_num', type=int, default=128,
							help='Number of hyperedges.')
		parser.add_argument('--keep_rate', type=float, default=0.5,
							help='Edge keep rate of graph dropout.')
		parser.add_argument('--temp', type=float, default=0.1,
							help='Temperature of the InfoNCE loss.')
		parser.add_argument('--ssl_reg', type=float, default=0.2,
							help='Weight of the hypergraph-graph contrastive loss.')
		return GeneralModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.emb_size = args.emb_size
		self.n_layers = args.n_layers
		self.hyper_num = args.hyper_num
		self.keep_rate = args.keep_rate
		self.temp = args.temp
		self.ssl_reg = args.ssl_reg
		self.eval_chunk = 4096
		self._eval_embeddings = None
		self.adj = self._build_adj(corpus).to(self.device)
		self.user_emb = nn.Parameter(nn.init.xavier_uniform_(torch.empty(self.user_num, self.emb_size)))
		self.item_emb = nn.Parameter(nn.init.xavier_uniform_(torch.empty(self.item_num, self.emb_size)))
		self.user_hyper = nn.Parameter(nn.init.xavier_uniform_(torch.empty(self.emb_size, self.hyper_num)))
		self.item_hyper = nn.Parameter(nn.init.xavier_uniform_(torch.empty(self.emb_size, self.hyper_num)))

	def forward(self, feed_dict):
		users, items = feed_dict['user_id'], feed_dict['item_id']
		embeds, gcn_embeds, hyper_embeds = self._encode(self.keep_rate if self.training else 1.0)
		user_vecs = embeds[:self.user_num][users]
		item_vecs = embeds[self.user_num:][items]
		prediction = (user_vecs[:, None, :] * item_vecs).sum(dim=-1)
		return {'prediction': prediction, 'embeds': embeds, 'gcn_embeds': gcn_embeds, 'hyper_embeds': hyper_embeds,
				'users': torch.unique(users), 'items': torch.unique(items)}

	def loss(self, out_dict):
		bpr_loss = super().loss(out_dict)
		ssl_loss = 0
		for gcn_embed, hyper_embed in zip(out_dict['gcn_embeds'], out_dict['hyper_embeds']):
			gcn_embed = gcn_embed.detach()
			ssl_loss += self._contrast(gcn_embed[:self.user_num], hyper_embed[:self.user_num], out_dict['users'])
			ssl_loss += self._contrast(gcn_embed[self.user_num:], hyper_embed[self.user_num:], out_dict['items'])
		return bpr_loss + self.ssl_reg * ssl_loss

	def train(self, mode=True):
		# BaseRunner starts each prediction pass with eval() (train(False)), including after a load.
		self._eval_embeddings = None
		return super().train(mode)

	@torch.no_grad()
	def get_embeddings(self):
		embeds, _, _ = self._encode(1.0)
		return embeds[:self.user_num], embeds[self.user_num:]

	@torch.no_grad()
	def inference(self, feed_dict):
		if self.training:
			user_embeds, item_embeds = self.get_embeddings()
		else:
			if self._eval_embeddings is None:
				self._eval_embeddings = self.get_embeddings()
			user_embeds, item_embeds = self._eval_embeddings
		user_vecs = user_embeds[feed_dict['user_id']]
		predictions = [(user_vecs[:, None, :] * item_embeds[chunk]).sum(dim=-1)
					   for chunk in feed_dict['item_id'].split(self.eval_chunk, dim=1)]
		return {'prediction': predictions[0] if len(predictions) == 1 else torch.cat(predictions, dim=1)}

	def _graph_inputs(self):
		"""Ego embeddings and node-to-hyperedge incidences shared by all layers."""
		ego_embeds = torch.cat([self.user_emb, self.item_emb], dim=0)
		user_hyper = self.user_emb @ self.user_hyper
		item_hyper = self.item_emb @ self.item_hyper
		return ego_embeds, user_hyper, item_hyper

	def _encode(self, keep_rate):
		ego_embeds, user_hyper, item_hyper = self._graph_inputs()
		all_embeds, gcn_embeds, hyper_embeds = [ego_embeds], [], []
		for _ in range(self.n_layers):
			adj = self._drop_edges(self.adj, keep_rate)
			gcn_embed = torch.sparse.mm(adj, all_embeds[-1])
			user_hyper_embed = self._hgnn(F.dropout(user_hyper, p=1 - keep_rate), all_embeds[-1][:self.user_num])
			item_hyper_embed = self._hgnn(F.dropout(item_hyper, p=1 - keep_rate), all_embeds[-1][self.user_num:])
			hyper_embed = torch.cat([user_hyper_embed, item_hyper_embed], dim=0)
			gcn_embeds.append(gcn_embed)
			hyper_embeds.append(hyper_embed)
			all_embeds.append(gcn_embed + hyper_embed)
		return torch.stack(all_embeds, dim=1).sum(dim=1), gcn_embeds, hyper_embeds

	@staticmethod
	def _hgnn(hyper_incidence, embeds):
		return hyper_incidence @ (hyper_incidence.transpose(0, 1) @ embeds)

	def _contrast(self, embeds1, embeds2, nodes):
		embeds1 = F.normalize(embeds1 + 1e-8, p=2)
		embeds2 = F.normalize(embeds2 + 1e-8, p=2)
		embeds1, embeds2 = embeds1[nodes], embeds2[nodes]
		nume = torch.exp((embeds1 * embeds2).sum(dim=-1) / self.temp)
		deno = torch.exp(embeds1 @ embeds2.t() / self.temp).sum(dim=-1) + 1e-8
		return -(nume / deno).log().mean()

	def _drop_edges(self, adj, keep_rate):
		if keep_rate >= 1.0:
			return adj
		values, indices = adj._values(), adj._indices()
		mask = (torch.rand_like(values) + keep_rate).floor().bool()
		return torch.sparse_coo_tensor(indices[:, mask], values[mask] / keep_rate, adj.shape)

	@staticmethod
	def _build_adj(corpus):
		data = corpus.data_df['train']
		user_item = sp.coo_matrix((np.ones(len(data)), (data['user_id'], data['item_id'])),
								  shape=(corpus.n_users, corpus.n_items)).tocsr()
		adj = sp.bmat([[None, user_item], [user_item.T, None]]).tocsr()
		degree = np.asarray(adj.sum(axis=1)).ravel()
		d_inv_sqrt = np.zeros_like(degree)
		np.power(degree, -0.5, out=d_inv_sqrt, where=degree > 0)
		adj = sp.diags(d_inv_sqrt) @ adj @ sp.diags(d_inv_sqrt)
		coo = adj.tocoo()
		indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
		values = torch.from_numpy(coo.data.astype(np.float32))
		return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce()

	class Dataset(GeneralModel.Dataset):
		def prepare(self):
			if 'neg_items' in self.data and not self.model.test_all:
				super().prepare()
