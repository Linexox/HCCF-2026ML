"""Run the course experiments from the repository root, independently of other ReChorus tasks."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
from helpers.BaseReader import BaseReader
from helpers.HCCFRunner import HCCFRunner
from models.general.BPRMF import BPRMF
from models.general.LightGCN import LightGCN
from models.general.HCCF import HCCF
from models.general.SemHCCF import SemHCCF
from utils import utils
from course_baselines import BUIR, DirectAU, NeuMF

DATA = {'grocery': 'Grocery_and_Gourmet_Food', 'ml1m': 'MovieLens_1M/ML_1MTOPK'}
BASE_MODELS = {'HCCF': HCCF, 'BPRMF': BPRMF, 'LightGCN': LightGCN,
               'BUIR': BUIR, 'DirectAU': DirectAU, 'NeuMF': NeuMF}
MODELS = {**BASE_MODELS, 'SemHCCF': SemHCCF}
VARIANTS = {
    'noSSL': ['--ssl_reg','0'],
    'noHyper': ['--ssl_reg','0','--use_hyper','0'],
    'hyper64': ['--hyper_num','64'],
    'ssl01': ['--ssl_reg','0.1'],
}
SEM_VARIANTS = {
    'SemNorm': ['--use_sem_align','0'],
    'SemAddHyper': ['--use_sem_hyper','1','--sem_hyper_weight','0.15','--use_sem_eval','1','--sem_fusion_weight','0.1'],
    'SemNoSSL': ['--ssl_reg','0'],
    'SemSSL001': ['--ssl_reg','0.001'],
    'SemReg002': ['--sem_reg','0.02'],
    'SemReg005': ['--sem_reg','0.05'],
    'SemReg03': ['--sem_reg','0.3'],
    'SemH64': ['--hyper_num','64'],
    'SemH256': ['--hyper_num','256'],
    'SemW005': ['--hyper_weight','0.05'],
    'SemW03': ['--hyper_weight','0.3'],
}
TOPK = [10,20]
METRICS = ['HR','RECALL','NDCG']


def config(dataset, tag, seed, root, epochs, patience):
    cls = SemHCCF if tag in SEM_VARIANTS else MODELS.get(tag, HCCF)
    parser = argparse.ArgumentParser()
    BaseReader.parse_data_args(parser)
    HCCFRunner.parse_runner_args(parser)
    cls.parse_model_args(parser)
    opts = ['--dataset', DATA[dataset], '--emb_size','32','--epoch',str(epochs),
            '--early_stop',str(patience),'--num_workers','0','--buffer','0',
            '--main_metric','NDCG@20','--model_path',str(root/'best.pt')]
    if cls is SemHCCF:
        opts += ['--keep_rate','0.8','--temp','0.2','--ssl_reg','0.02' if dataset=='grocery' else '0',
                 '--hyper_weight','0.15','--sem_reg','0.1'] + SEM_VARIANTS.get(tag, [])
    elif cls is HCCF:
        opts += ['--ssl_reg','0.2' if dataset=='grocery' else '0.5'] + VARIANTS.get(tag, [])
    else:
        opts += ['--l2','1e-6']
    if cls in (BUIR, DirectAU):
        opts += ['--num_neg','0']
    if cls is DirectAU:
        opts += ['--gamma','0.3']
    if cls is NeuMF:
        opts += ['--dropout','0.2']
    args = parser.parse_args(opts)
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.train, args.log_file, args.random_seed = 1, str(root/'epochs.csv'), seed
    return cls, args


def experiment(dataset, tag, seed, root, epochs, patience, corpus):
    cls, args = config(dataset, tag, seed, root, epochs, patience)
    cfg = dict(vars(args), model=cls.__name__, tag=tag, device=str(args.device),
               torch=torch.__version__, gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU',
               checksums={p:hashlib.sha256((Path(args.path)/args.dataset/(p+'.csv')).read_bytes()).hexdigest()
                          for p in ['train','dev','test']})
    if (root/'result.json').exists():
        if json.loads((root/'config.json').read_text()) != cfg:
            raise ValueError(f'Existing config differs in {root}. Select a new --out.')
        print('Already completed', root)
        return corpus
    root.mkdir(parents=True, exist_ok=True)
    (root/'config.json').write_text(json.dumps(cfg, indent=2))
    print('START',root, time.strftime('%FT%T'),flush=True)
    utils.init_seed(seed)
    if corpus is None:
        corpus = BaseReader(args)
    model = cls(args, corpus).to(args.device)
    ds = {p: cls.Dataset(model, corpus, p) for p in ['train','dev','test']}
    runner = HCCFRunner(args)
    runner.sampler = torch.Generator(device=args.device).manual_seed(seed)
    best, best_epoch = -1, 0
    start = time.perf_counter()
    if args.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    with (root/'epochs.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch','loss','train_s','dev_s','HR@20','RECALL@20','NDCG@20'])
        for epoch in range(1,args.epoch+1):
            t = time.perf_counter()
            loss = runner.fit(ds['train'], epoch)
            t1 = time.perf_counter()
            if not math.isfinite(loss):
                raise FloatingPointError(f'Loss {loss} at {epoch}')
            dev = runner.evaluate(ds['dev'], [20], METRICS)
            score = dev[args.main_metric]
            writer.writerow([epoch,loss,t1-t,time.perf_counter()-t1,*dev.values()])
            f.flush()
            if score > best:
                best, best_epoch = score, epoch
                torch.save(model.state_dict(), root/'pending.pt')
                os.replace(root/'pending.pt', args.model_path)
            if epoch % 5 == 0 or epoch == 1:
                print(root, epoch, f'loss={loss:.5f} dev={score:.6f} best={best:.6f}@{best_epoch}',flush=True)
            if args.early_stop and epoch - best_epoch >= args.early_stop:
                break
    model.load_state_dict(torch.load(args.model_path,map_location=args.device,weights_only=True))
    report = dict(dataset=dataset, tag=tag, seed=seed, best_epoch=best_epoch, epochs=epoch,
                  parameters=model.count_variables(), train_dev_seconds=time.perf_counter()-start,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20 if args.device.type=='cuda' else 0)
    for split in ('dev','test'):
        report[split] = runner.evaluate(ds[split],TOPK,METRICS)
    assert abs(report['dev'][args.main_metric]-best) < 1e-6
    runner.export(ds['test'],root/'top20.tsv')
    (root/'pending.json').write_text(json.dumps(report,indent=2))
    os.replace(root/'pending.json',root/'result.json')
    print('DONE',json.dumps(report),flush=True)
    return corpus


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--datasets',nargs='+',choices=DATA,default=list(DATA))
    p.add_argument('--models',nargs='+',choices=[*MODELS,*VARIANTS,*SEM_VARIANTS],default=list(BASE_MODELS))
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--out',type=Path,default=Path('log/course/runs'))
    a = p.parse_args()
    for data in a.datasets:
        corpus = None
        for tag in a.models:
            path = a.out / data / tag / f'seed{a.seed}'
            corpus = experiment(data,tag,a.seed,path,a.epochs,a.patience,corpus)
