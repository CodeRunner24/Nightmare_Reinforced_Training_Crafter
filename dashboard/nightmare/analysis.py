"""Protocol-strict aggregation. Never turns incomplete seeds into a final result."""
import json
import csv
from pathlib import Path
import numpy as np
from . import service as s
import crafter


def episode_summary(episodes):
    if not episodes:
        return None
    rates = {k: 100 * np.mean([e['achievements'].get(k, 0) > 0 for e in episodes]) for k in crafter.constants.achievements}
    return dict(score=float(np.expm1(np.log1p(list(rates.values())).mean())),
                reward=float(np.mean([e['reward'] for e in episodes])),
                length=float(np.mean([e['episode_length'] for e in episodes])),
                death_rate=float(np.mean([e['terminal'] for e in episodes])),
                episodes=len(episodes), rates=rates)


def paired_intervals(baseline, nightmare, draws=10000):
    baseline, nightmare = np.asarray(baseline, float), np.asarray(nightmare, float)
    if baseline.shape != (3,) or nightmare.shape != (3,):
        raise ValueError('Üç eşleşmiş seed gerekli; episode sayısı seed sayısı yerine kullanılmaz.')
    rng = np.random.default_rng(620)
    index = rng.integers(0, 3, (draws, 3))
    def result(values):
        lo, hi = np.percentile(values[index].mean(1), [2.5, 97.5])
        return dict(mean=float(values.mean()), lower95=float(lo), upper95=float(hi))
    return dict(baseline=result(baseline), nightmare=result(nightmare),
                paired_difference=result(nightmare-baseline), seeds=3, draws=draws,
                limitation='Three seeds yield coarse, uncertain bootstrap intervals; no significance claim.')


def compare_runs():
    groups = {}
    matched_signature = None
    for name in s.runs():
        folder = s.run_path(name)
        job = s.read_json(folder / 'job.json', {})
        if job.get('mode') != 'train' or job.get('steps') != 100000 or job.get('debug'):
            continue
        data = s.snapshot(name)
        cfg = data['parsed_config']
        if (data['status'] != 'completed' or data['step'] != 100000 or job.get('batch') != 14 or
                job.get('replay') != 20000 or job.get('protocol_version') != 2 or
                cfg.get('run', {}).get('train_ratio') != 512 or
                cfg.get('agent', {}).get('imag_length') != 15 or cfg.get('batch_size') != 14 or
                cfg.get('batch_length') != 64 or cfg.get('replay',{}).get('size') != 20000 or
                cfg.get('task') != 'crafter_reward' or
                cfg.get('seed') != job.get('seed') or cfg.get('run',{}).get('envs') != 1 or
                cfg.get('agent',{}).get('dyn',{}).get('rssm',{}).get('deter') != 8192 or
                cfg.get('agent',{}).get('nightmare',{}).get('enabled') != (job.get('method')=='nightmare')):
            continue
        model = {k:v for k,v in cfg['agent'].items() if k!='nightmare'}
        signature = json.dumps(dict(model=model,replay=cfg['replay'],environment=cfg.get('env',{}),
                                    jax=cfg.get('jax',{})),sort_keys=True)
        if matched_signature is not None and signature != matched_signature:
            raise ValueError('Model, loss, replay veya ortam ayarları eşleşmiyor; adil karşılaştırma yapılamaz.')
        matched_signature = signature
        key = (job.get('method'), job.get('seed'))
        if key in groups:
            raise ValueError(f'Aynı yöntem/seed için birden fazla tam run var: {key}. Önce hangi run kullanılacağını belirleyin.')
        groups[key] = dict(name=name, summary=episode_summary(data['episodes']))
    required = [(method, seed) for method in ('baseline', 'nightmare') for seed in (0,1,2)]
    missing = [f'{method}/seed{seed}' for method, seed in required if not groups.get((method,seed), {}).get('summary')]
    if missing:
        return dict(status='incomplete', missing=missing, message='100K sonuçları tamamlanmadı. Güven aralığı veya üstünlük sonucu üretilmedi.')
    metrics = {}
    for key in ('score', 'reward', 'length', 'death_rate'):
        metrics[key] = paired_intervals([groups['baseline',seed]['summary'][key] for seed in (0,1,2)],
                                       [groups['nightmare',seed]['summary'][key] for seed in (0,1,2)])
    evaluation = []
    for (method,seed), train in groups.items():
        candidates = []
        for name in s.runs():
            folder = s.run_path(name)
            job = s.read_json(folder / 'job.json', {})
            result = s.read_json(folder / 'worker_result.json', {})
            episodes = s.jsonl(folder / 'episodes.jsonl')
            if (job.get('mode') == 'eval' and job.get('source') == train['name'] and
                    result.get('returncode') == 0 and result.get('evaluation_complete') and len(episodes) == 30):
                candidates.append(dict(run=name, summary=episode_summary(episodes)))
        if len(candidates) != 1:
            return dict(status='evaluation_incomplete', metrics=metrics,
                        message=f'{method}/seed{seed} için tek bir 30-episode final değerlendirmesi gerekli.')
        evaluation.append(dict(method=method, seed=seed, **candidates[0]))
    eval_metrics = {}
    for key in ('score','reward','length','death_rate'):
        eval_metrics[key] = paired_intervals(
            [next(e for e in evaluation if e['method']=='baseline' and e['seed']==seed)['summary'][key] for seed in (0,1,2)],
            [next(e for e in evaluation if e['method']=='nightmare' and e['seed']==seed)['summary'][key] for seed in (0,1,2)])
    report = dict(status='complete', metrics=metrics, evaluation_metrics=eval_metrics,
                  runs=[dict(method=m, seed=k, **v) for (m,k),v in groups.items()], final_policy_evaluation=evaluation)
    s.atomic_json(s.RUNTIME / 'comparison.json', report)
    with (s.RUNTIME / 'comparison.csv').open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['scope','metric','method','mean','lower95','upper95','seeds'])
        for scope, results in [('training',metrics),('final_policy_30ep',eval_metrics)]:
            for key, result in results.items():
                for method in ('baseline','nightmare','paired_difference'):
                    writer.writerow([scope,key,method,*[result[method][k] for k in ('mean','lower95','upper95')],3])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for axis,(metric,result) in zip(axes.flat,metrics.items()):
        means=[result[m]['mean'] for m in ('baseline','nightmare')]
        intervals=np.array([[result[m]['lower95'],result[m]['upper95']] for m in ('baseline','nightmare')])
        axis.bar(['DreamerV3','Nightmare'],means,color=['#afc3d8','#7465db'])
        axis.errorbar([0,1],means,yerr=np.stack([np.array(means)-intervals[:,0],intervals[:,1]-np.array(means)]),fmt='none',ecolor='#273850',capsize=6)
        axis.set_title(metric+' · training episodes'); axis.grid(axis='y',alpha=.15)
    fig.suptitle('100K matched comparison · 3 seeds · 95% paired bootstrap')
    fig.tight_layout(); fig.savefig(s.RUNTIME/'comparison.png',dpi=160); plt.close(fig)
    return report
