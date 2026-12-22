"""Run with PYTHONPATH=src python -m unittest discover -s tests."""
import argparse
import ast
import csv
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from course import HCCFRunner, DirectAU, config
from models.general.DirectAU import DirectAU as OriginalAU


class RankingTests(unittest.TestCase):
    def setUp(self):
        args = HCCFRunner.parse_runner_args(argparse.ArgumentParser()).parse_args([])
        args.train, args.log_file, args.eval_batch_size = 1, '', 1
        self.runner = HCCFRunner(args)
        model = SimpleNamespace(device='cpu', eval=lambda: None,
            get_embeddings=lambda: (torch.tensor([[0.],[1.],[-1.]]),
                                    torch.tensor([[100.],[4.],[3.],[2.],[1.]])))
        self.ds = SimpleNamespace(model=model, data={'user_id':[2,1,1,1],'item_id':[3,2,4,4]},
                                  corpus=SimpleNamespace(train_clicked_set={1:{1},2:{4}}))

    def test_multi_positive_macro(self):
        # User 1 ranks 2,3,4 with hits 1,3. User 2 ranks 3,2,1 with hit 1.
        res = self.runner.evaluate(self.ds,[1,2,3],['NDCG','HR','RECALL'])
        self.assertEqual(res['HR@1'],1.)
        self.assertEqual(res['RECALL@1'],.75)
        self.assertEqual(res['RECALL@3'],1.)
        self.assertAlmostEqual(res['NDCG@3'],(1+1.5/(1+1/math.log2(3)))/2)
        with self.assertRaises(ValueError):
            self.runner.evaluate(self.ds,[2],['TYPO'])

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'export.tsv'
            self.runner.export(self.ds,path,100)
            with path.open() as f:
                records = list(csv.DictReader(f,delimiter='\t'))
        self.assertEqual([ast.literal_eval(x['rec_items']) for x in records], [[2,3,4],[3,2,1]])

    def test_overlap(self):
        self.ds.data['item_id'][0] = 4
        with self.assertRaises(ValueError):
            self.runner.evaluate(self.ds,[1],['HR'])

    def test_directau_loss_gradient(self):
        torch.manual_seed(17)
        x = torch.randn(21, 8, dtype=torch.float64, requires_grad=True)
        # Repeated user IDs occur inside a real batch.
        z = torch.cat([x, x[:3]], dim=0)
        expected = OriginalAU.uniformity(z)
        actual = DirectAU.uniformity(z)
        torch.testing.assert_close(expected, actual)
        g1, = torch.autograd.grad(expected, x, retain_graph=True)
        g2, = torch.autograd.grad(actual, x)
        torch.testing.assert_close(g1, g2)

    def test_model_paths(self):
        frame = pd.DataFrame({'user_id':[1,1,2,2,3,3], 'item_id':[1,2,3,4,2,3]})
        corpus = SimpleNamespace(data_df={'train':frame}, n_users=4,n_items=5,
                                 train_clicked_set={1:{1,2},2:{3,4},3:{2,3}})
        for name in ['HCCF','BPRMF','LightGCN','BUIR','DirectAU','NeuMF','noSSL','noHyper']:
            with self.subTest(name=name):
                cls, args = config('grocery',name,0,Path('.'),1,1)
                args.device = torch.device('cpu')
                model = cls(args,corpus)
                ds = cls.Dataset(model,corpus,'train')
                runner = HCCFRunner(args)
                if name == 'BUIR':
                    target = model.user_target.weight.detach().clone()
                seen = []
                def inspect(module, inputs, outputs):
                    b = inputs[0]
                    for u,items in zip(b['user_id'].tolist(),b['item_id'].tolist()):
                        i = items[0]
                        self.assertIn(i, corpus.train_clicked_set[u])
                        if name in ('BUIR','DirectAU'):
                            self.assertEqual(len(items), 1)
                        else:
                            self.assertEqual(len(items), 2)
                            self.assertNotIn(items[1], corpus.train_clicked_set[u])
                            self.assertGreater(items[1], 0)
                        seen.append((u,i))
                    if name == 'HCCF':
                        self.assertTrue(torch.equal(outputs['items'],torch.unique(b['item_id'][:,0])))
                hook = model.register_forward_hook(inspect)
                self.assertTrue(math.isfinite(runner.fit(ds)))
                hook.remove()
                self.assertEqual(len(seen),6)
                model.eval()
                if name == 'BUIR':
                    self.assertFalse(torch.equal(target, model.user_target.weight))
                    torch.testing.assert_close(model.user_target.weight,
                        target * model.momentum + model.user_online.weight * (1 - model.momentum))
                batch={'user_id':torch.tensor([1,2]), 'item_id':torch.tensor([[3,4],[2,4]]), 'batch_size':2,'phase':'test'}
                result = model(batch)
                if hasattr(model,'full_scorer'):
                    scores = model.full_scorer()(batch['user_id'])
                else:
                    u,i = model.get_embeddings()
                    scores = u[batch['user_id']] @ i.T
                torch.testing.assert_close(result['prediction'],scores.gather(1,batch['item_id']))
                if name=='HCCF':
                    self.assertEqual(result['items'].tolist(),[2,3])

    def test_semhccf_paths(self):
        frame = pd.DataFrame({'user_id':[1,1,2,2,3,3], 'item_id':[1,2,3,4,2,3]})
        corpus = SimpleNamespace(data_df={'train':frame}, n_users=4,n_items=5,
                                 train_clicked_set={1:{1,2},2:{3,4},3:{2,3}})
        rng = np.random.default_rng(0)
        sem = np.zeros((5, 16), dtype=np.float32)
        sem[1:] = rng.normal(size=(4, 16))
        with tempfile.TemporaryDirectory() as tmp:
            sem_path = Path(tmp)/'item_sem_emb.npy'
            np.save(sem_path, sem)
            for name in ['SemHCCF','SemNorm','SemAddHyper','SemNoSSL','SemSSL001']:
                with self.subTest(name=name):
                    cls, args = config('grocery',name,0,Path('.'),1,1)
                    args.device = torch.device('cpu')
                    args.sem_emb_path = str(sem_path)
                    model = cls(args,corpus)
                    ds = cls.Dataset(model,corpus,'train')
                    runner = HCCFRunner(args)
                    self.assertTrue(math.isfinite(runner.fit(ds)))
                    if name == 'SemNorm':
                        self.assertFalse(hasattr(model, 'sem_projector'))
                        self.assertFalse(hasattr(model, 'sem_reconstructor'))
                    else:
                        self.assertFalse(model.item_sem_emb[0].any())
                    model.eval()
                    batch={'user_id':torch.tensor([1,2]), 'item_id':torch.tensor([[3,4],[2,4]]), 'batch_size':2,'phase':'test'}
                    result = model(batch)
                    u,i = model.get_embeddings()
                    torch.testing.assert_close(result['prediction'], (u[batch['user_id']] @ i.T).gather(1,batch['item_id']))
                    if result['gcn_embeds']:
                        for g, h in zip(result['gcn_embeds'], result['hyper_embeds']):
                            self.assertLessEqual(h.norm(dim=1).mean().item(), 1.5 * g.norm(dim=1).mean().item() + 1e-6)


if __name__ == '__main__':
    unittest.main()
