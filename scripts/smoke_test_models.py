"""CPU smoke checks for HCCF and SemHCCF. Run from the repo with python3 scripts/smoke_test_models.py."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from helpers.BaseRunner import BaseRunner
from helpers.HCCFRunner import HCCFRunner
from models.general import HCCF, SemHCCF


def make_corpus():
    train = pd.DataFrame({'user_id': [1, 1, 2, 2, 3, 3], 'item_id': [1, 2, 2, 3, 4, 5]})
    test = pd.DataFrame({'user_id': [1, 2, 1], 'item_id': [6, 7, 8]})
    dev = test.assign(neg_items=[list(range(9, 108)) for _ in range(len(test))])
    return SimpleNamespace(
        n_users=5, n_items=108, data_df={'train': train, 'dev': dev, 'test': test},
        train_clicked_set={1: {1, 2}, 2: {2, 3}, 3: {4, 5}, 4: set()},
        residual_clicked_set={1: {6, 8}, 2: {7}, 3: set(), 4: set()},
    )


def check_gradient(parameter):
    grad = parameter.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


@torch.no_grad()
def check_layer_norms(model):
    model.eval()
    pooled, gcn_layers, hyper_layers = model._encode(1.0)
    assert len(gcn_layers) == len(hyper_layers) == 2
    ego = torch.cat([model.user_emb, model.item_emb])
    if model.sem_init:
        projected = model.sem_projector(torch.cat([model.user_sem_emb, model.item_sem_emb]))
        ego = ego + model.sem_init_weight * ego.norm(dim=1, keepdim=True) * F.normalize(projected)
    current = ego
    weight = model.hyper_weight + (model.sem_hyper_weight if model.use_sem_hyper else 0)
    ratios = []
    for gcn, hyper in zip(gcn_layers, hyper_layers):
        # Check each side independently: a large item table can hide unstable user routing.
        for part in (slice(None, model.user_num), slice(model.user_num, None)):
            assert hyper[part].norm() <= weight * current[part].norm() + 1e-6
            assert hyper[part].norm() <= 1.5 * max(gcn[part].norm(), ego[part].norm())
        assert hyper.norm() <= 1.5 * gcn.norm()
        ratios.append(hyper.norm().item() / gcn.norm().item())
        current = gcn + hyper
    mean = (ego + sum(gcn_layers) + sum(hyper_layers)) / 3
    if model.use_sem_eval and model.sem_fusion_weight > 0:
        torch.testing.assert_close((pooled - mean).norm(dim=1), model.sem_fusion_weight * mean.norm(dim=1))
    else:
        torch.testing.assert_close(pooled, mean)
    return ratios


@torch.no_grad()
def check_routing(model):
    # Repeating nodes must not amplify the operator. Only form the dense kernel on this tiny fixture.
    for nodes in (model.user_emb, model.user_emb.repeat(10, 1)):
        h = model._normalized_incidence(nodes, model.user_hyper, model.hyper_temp)
        kernel = h @ h.T
        torch.testing.assert_close(kernel.sum(dim=1), torch.ones(len(nodes)))
        assert torch.linalg.matrix_norm(kernel, ord=2) <= 1 + 1e-5


def check_reconstruction(model):
    model.eval()  # Disable dropout when comparing joint and individual losses.
    users, targets = model.user_emb, model.user_sem_emb
    empty = model._alignment(users, targets, torch.tensor([0, 4]))
    assert empty.item() == 0
    loss = model._alignment(users, targets, torch.tensor([0, 1, 2, 4]))
    individual = [model._alignment(users, targets, torch.tensor([i])) for i in (1, 2)]
    torch.testing.assert_close(loss, torch.stack(individual).mean())
    assert 0 <= loss.item() <= 2
    grad, = torch.autograd.grad(loss, users)
    assert (grad[1:3].norm(dim=1) > 0).all() and not grad[[0, 4]].any()


def check_training(model, corpus):
    train = model.Dataset(model, corpus, 'train')
    train.prepare()
    train.actions_before_epoch()
    batch = train.collate_batch([train[i] for i in range(len(train))])
    model.train()
    loss = model.loss(model(batch))
    assert torch.isfinite(loss), loss
    loss.backward()
    check_gradient(model.user_emb)
    check_gradient(model.item_emb)
    if isinstance(model, SemHCCF.SemHCCF):
        check_gradient(model.user_hyper)
        check_gradient(model.item_hyper)
        if model.use_sem_align:
            check_gradient(model.sem_reconstructor[0].weight)
            check_gradient(model.sem_reconstructor[-1].weight)
        else:
            assert not hasattr(model, 'sem_reconstructor')
        if model.use_sem_hyper or model.sem_init or (model.use_sem_eval and model.sem_fusion_weight > 0):
            check_gradient(model.sem_projector[0].weight)
        else:
            assert not hasattr(model, 'sem_projector')
        if model.use_sem_hyper:
            check_gradient(model.sem_user_hyper)
            check_gradient(model.sem_item_hyper)
    return loss.item()


def check_evaluation(model, corpus, runner):
    model.eval()
    users, items = model.get_embeddings()
    scores = users @ items.T
    assert torch.isfinite(scores).all()
    dev = model.Dataset(model, corpus, 'dev')
    dev.prepare()
    batch = dev.collate_batch([dev[i] for i in range(len(dev))])
    expected = scores[batch['user_id'][:, None], batch['item_id']]
    assert expected.shape == (3, 100)
    np.testing.assert_allclose(runner.predict(dev), expected.numpy(), rtol=1e-5, atol=1e-5)
    metrics = ['NDCG', 'HR']
    sampled = runner.evaluate(dev, [5], metrics)
    assert sampled == BaseRunner.evaluate_method(expected.numpy(), [5], metrics)

    # Yelp-style rows without negatives and forced full ranking must agree.
    test = model.Dataset(model, corpus, 'test')
    test.prepare()
    metrics = ['NDCG', 'HR', 'RECALL']
    full = runner.evaluate(test, [5], metrics)
    model.test_all = 1
    forced = model.Dataset(model, corpus, 'dev')
    forced.prepare()
    assert runner.evaluate(forced, [5], metrics) == full
    assert all(0 <= value <= 1 for value in full.values())
    model.test_all = 0
    return scores


def check_known_ranks(args, corpus, runner):
    # Without propagation, item 1 (seen) outranks 6. Only user 1 hits, once in two positives.
    model = HCCF.HCCF(argparse.Namespace(**{**vars(args), 'n_layers': 0}), corpus)
    with torch.no_grad():
        model.user_emb.zero_()[:, 0] = 1
        model.item_emb.zero_()[[1, 6, 9, 10, 11, 12], 0] = torch.arange(6., 0., -1.)
    test = model.Dataset(model, corpus, 'test')
    result = runner.evaluate(test, [5], ['NDCG', 'HR', 'RECALL'])
    assert result['HR@5'] == 0.5 and result['RECALL@5'] == 0.25
    np.testing.assert_allclose(result['NDCG@5'], 0.5 / (1 + 1 / np.log2(3)))
    dev = model.Dataset(model, corpus, 'dev')
    dev.prepare()
    before = runner.evaluate(dev, [5], ['HR'])
    assert before['HR@5'] == 1 / 3
    model.train()
    with torch.no_grad():
        model.item_emb[6, 0] = -1
    assert runner.evaluate(dev, [5], ['HR'])['HR@5'] == 0


def main():
    torch.set_num_threads(1)
    np.random.seed(7)
    corpus = make_corpus()
    parser = HCCFRunner.parse_runner_args(argparse.ArgumentParser())
    SemHCCF.SemHCCF.parse_model_args(parser)
    args = parser.parse_args(['--emb_size', '8', '--hyper_num', '6', '--num_workers', '0',
                              '--eval_batch_size', '2', '--sem_temp', '0'])
    args.train, args.log_file, args.device = 1, '', torch.device('cpu')
    runner = HCCFRunner(args)
    check_known_ranks(args, corpus, runner)
    with TemporaryDirectory() as directory:
        args.path, args.dataset = directory, 'tiny'
        path = Path(directory) / args.dataset / 'item_sem_emb.npy'
        path.parent.mkdir()
        features = np.random.randn(corpus.n_items, 12) + 5
        features[0] = 1000  # Padding must not influence the catalog mean.
        centered = features[1:] - features[1:].mean(axis=0)
        expected_items = F.normalize(torch.tensor(centered, dtype=torch.float32))
        torch.manual_seed(7)
        baseline = HCCF.HCCF(args, corpus)
        loss = check_training(baseline, corpus)
        check_evaluation(baseline, corpus, runner)
        print(f'HCCF loss={loss:.4f} OK')
        # Norm-HCCF must run with no feature file. A low SSL temperature stresses logit stability.
        norm_args = parser.parse_args([
            '--use_sem_align', '0', '--use_sem_hyper', '0', '--sem_fusion_weight', '0',
            '--temp', '0.001',
        ], namespace=argparse.Namespace(**vars(args)))
        torch.manual_seed(7)
        norm = SemHCCF.SemHCCF(norm_args, corpus)
        check_routing(norm)
        loss = check_training(norm, corpus)
        norm_scores = check_evaluation(norm, corpus, runner)
        ratios = check_layer_norms(norm)
        print(f'Norm-HCCF loss={loss:.4f} L1/L2 hyper/GCN={ratios[0]:.3f}/{ratios[1]:.3f} OK')

        np.save(path, features)
        # Independent semantic paths, including fusion alone and its explicit off switch.
        for align, hyper, init, fusion, use_eval in [
            (1, 1, 0, 0.1, 1), (1, 0, 0, 0, 1), (0, 1, 0, 0, 1),
            (0, 0, 1, 0, 1), (0, 0, 0, 0.1, 1), (0, 0, 0, 0.1, 0),
        ]:
            args.use_sem_align, args.use_sem_hyper, args.sem_init = align, hyper, init
            args.sem_fusion_weight, args.use_sem_eval = fusion, use_eval
            torch.manual_seed(7)
            config = args
            if init:
                config = parser.parse_args([
                    '--sem_init_weight', '0.15', '--hyper_weight', '0.25', '--hyper_temp', '0.3',
                ], namespace=argparse.Namespace(**vars(args)))
            model = SemHCCF.SemHCCF(config, corpus)
            if align or hyper or init or (fusion and use_eval):
                assert not model.item_sem_emb.requires_grad and not model.user_sem_emb.requires_grad
                assert not model.item_sem_emb[0].any()
                torch.testing.assert_close(model.item_sem_emb[1:], expected_items)
                torch.testing.assert_close(model.item_sem_emb[1:].norm(dim=1), torch.ones(corpus.n_items - 1))
                prior = expected_items[:2].mean(0)
                torch.testing.assert_close(model.user_sem_emb[1], F.normalize(prior, dim=0))
                assert not model.user_sem_emb[[0, 4]].any()
            if align:
                check_reconstruction(model)
            loss = check_training(model, corpus)
            scores = check_evaluation(model, corpus, runner)
            ratios = check_layer_norms(model)
            if not (hyper or init or (fusion and use_eval)):
                # Alignment changes the loss, not the untrained encoder.
                torch.testing.assert_close(scores, norm_scores)
            else:
                assert not torch.allclose(scores, norm_scores)
            print(f'SemHCCF align={align} hyper={hyper} init={init} fusion={fusion * use_eval} '
                  f'loss={loss:.4f} L1/L2 hyper/GCN={ratios[0]:.3f}/{ratios[1]:.3f} OK')
        args.use_sem_align = 1
        args.sem_emb_path = str(path)
        np.save(path, features[:-1])
        with np.testing.assert_raises(ValueError):
            SemHCCF.SemHCCF(args, corpus)
    print('CPU smoke tests passed: training, gradients, sampled and full ranking.')


if __name__ == '__main__':
    main()
