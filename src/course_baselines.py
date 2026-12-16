"""ReChorus baselines with equivalent batched scoring for full ranking."""
import torch
import torch.nn.functional as F

from models.general.BUIR import BUIR as ReChorusBUIR
from models.general.DirectAU import DirectAU as ReChorusDirectAU
from models.general.NeuMF import NeuMF as ReChorusNeuMF


class BUIR(ReChorusBUIR):
    def get_embeddings(self):
        # u.P(i) + P(u).i is a dot product of two concatenated vectors.
        users, items = self.user_online.weight, self.item_online.weight
        return (torch.cat((users, self.predictor(users)), dim=1),
                torch.cat((self.predictor(items), items), dim=1))

    def after_optimizer_step(self):
        self._update_target()


class DirectAU(ReChorusDirectAU):
    def get_embeddings(self):
        return self.u_embeddings.weight, self.i_embeddings.weight

    @staticmethod
    def uniformity(x):
        # Same unordered pairs as torch.pdist, using GEMM to avoid the
        # large (batch x batch x embedding) temporary in pdist backward.
        x = F.normalize(x, dim=-1)
        n = len(x)
        if n < 2:
            return x.sum() * 0
        sq = x.square().sum(dim=1)
        log_kernel = 4 * (x @ x.T) - 2 * (sq[:, None] + sq[None, :])
        log_kernel.fill_diagonal_(-torch.inf)
        return (log_kernel.exp().sum() / (n * (n - 1))).log()


class NeuMF(ReChorusNeuMF):
    def full_scorer(self):
        """Precompute both halves of the first affine layer for inference."""
        if self.training:
            raise RuntimeError('Call eval() before full ranking')
        d = self.emb_size
        weights = self.prediction.weight[0]
        mf_users = self.mf_u_embeddings.weight * weights[:d]
        mf_items = self.mf_i_embeddings.weight
        first = self.mlp[0]
        left = F.linear(self.mlp_u_embeddings.weight, first.weight[:, :d], first.bias)
        right = F.linear(self.mlp_i_embeddings.weight, first.weight[:, d:])

        def score(ids):
            hidden = (left[ids, None, :] + right[None, :, :]).relu_()
            for layer in self.mlp[1:]:
                hidden = layer(hidden).relu_()
            return mf_users[ids] @ mf_items.T + hidden @ weights[d:]

        return score
