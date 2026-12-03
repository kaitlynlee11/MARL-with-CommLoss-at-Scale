"""Plot validation success averaged across all 15 training seeds, without padding."""
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'.tools/matplotlib-cache'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/learning-curves-15-seeds'
FIGURES = ROOT / 'docs/result-discussion/figures/learning-curves'
SEEDS = list(range(42,57))
BASE = ROOT / 'results/baseline-agent-spacing04-15-seeds-20261109'
ADAPTIVE = ROOT / 'results/adaptive-zero-loss-15-seeds-20261110'
WARM = ROOT / 'results/warm-no-communication-15-seeds-20261112'
LABELS = {'full':'Full communication','fixed_5':'Fixed-5 communication','none':'No communication',
          'adaptive':'Adaptive','warm_none':'Warm-start no communication'}
COLORS = {'full':'#0072B2','fixed_5':'#D55E00','none':'#666666','adaptive':'#009E73','warm_none':'#CC79A7'}


def csv_write(path, rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    FIGURES.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none','savefig.dpi':300})
    sources={};native=[];curves={};summary={};final=[]
    for policy in LABELS:
        traces=[]
        for seed in SEEDS:
            if policy in ('full','fixed_5','none'):
                dirs=[BASE/f'seed-{seed}/{policy}/{phase}' for phase in ('initial','refine')]
            else:
                dirs=[(ADAPTIVE if policy=='adaptive' else WARM)/f'seed-{seed}/training']
            values={}
            for d in dirs:
                config=json.loads((d/'config.json').read_text())
                assert config['horizon']==100 and config['min_agent_distance']==config['min_landmark_distance']==.4
                assert not config['terminate_on_collision'] and config['seed']==seed
                path=d/'learning.jsonl';raw=path.read_bytes()
                sources[path.relative_to(ROOT).as_posix()]=hashlib.sha256(raw).hexdigest()
                records=[json.loads(line) for line in raw.decode().splitlines()]
                for r in records:
                    if 'validation' not in r:continue
                    assert r['steps']%100==0
                    x=r['steps']/100
                    y=r['validation']['success']
                    assert 0<=y<=1
                    values[x]=y
                    native.append(dict(policy=policy,training_seed=seed,phase=d.name,
                        training_world_steps=r['steps'],training_episodes=x,validation_success=y,
                        validation_worlds=config['validation_episodes']))
            xs=np.array(sorted(values));ys=np.array([values[x] for x in xs])
            assert len(xs)>1 and np.all(np.diff(xs)>0)
            traces.append((xs,ys))
            final.append(dict(policy=policy,training_seed=seed,last_training_episode=xs[-1],
                              last_logged_validation_success=ys[-1]))
        lo=max(x[0] for x,y in traces);hi=min(x[-1] for x,y in traces)
        grid=np.unique(np.concatenate([x[(x>=lo)&(x<=hi)] for x,y in traces]))
        matrix=np.stack([np.interp(grid,x,y) for x,y in traces])
        assert matrix.shape==(15,len(grid))
        avg=matrix.mean(0);sd=matrix.std(0,ddof=1)
        curves[policy]=(grid,avg,sd)
        summary[policy]=dict(seeds=15,first_mean_episode=float(lo),last_mean_episode=float(hi),
            shortest_run_episodes=float(hi),longest_run_episodes=float(max(x[-1] for x,y in traces)),
            points=len(grid),axis_offset_for_accounted_initializer_episodes=89600 if policy in ('adaptive','warm_none') else 0)
        rows=[dict(policy=policy,training_episodes=float(x),mean_validation_success=float(y),
                   seed_sample_sd=float(s),contributing_seeds=15) for x,y,s in zip(grid,avg,sd)]
        csv_write(OUT/f'{policy}-mean-learning-curve.csv',rows)
    csv_write(OUT/'native-validation-observations.csv',native)
    csv_write(OUT/'final-validation-observations.csv',final)
    def decorate(ax):
        ax.set_ylim(0,1);ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k'))
        ax.grid(alpha=.2);ax.set_axisbelow(True)
        ax.set_ylabel('Validation success rate')
    def draw(ax,policy,offset=0):
        x,y,s=curves[policy];x=x+offset
        ax.plot(x,y,label=LABELS[policy],color=COLORS[policy],lw=1.8)
        ax.fill_between(x,np.clip(y-s,0,1),np.clip(y+s,0,1),color=COLORS[policy],alpha=.13,lw=0)
    def save(fig,name):
        fig.savefig(FIGURES/f'{name}.png',bbox_inches='tight')
        fig.savefig(FIGURES/f'{name}.svg',bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for p in ('full','fixed_5','none'):draw(axes[0],p)
    for p in ('adaptive','warm_none'):draw(axes[1],p)
    for ax in axes:decorate(ax);ax.legend(loc='lower right',frameon=False,fontsize=9)
    axes[0].set_title('A. Policies trained from scratch');axes[0].set_xlabel('Training episodes')
    axes[1].set_title('B. Policies trained from matched warm starts')
    axes[1].set_xlabel('Additional training episodes after warm start')
    axes[0].axvline(83200,color='#999999',ls=':',lw=1)
    fig.suptitle('Learning curves across 15 independent training seeds',fontsize=14)
    fig.text(.5,.015,'Lines: equal-seed means. Shading: ±1 seed SD. Every mean includes all 15 seeds; no endpoint padding.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.94));save(fig,'scheduler-learning-curves-15-seeds')
    fig,ax=plt.subplots(figsize=(10,5.5))
    for p in LABELS:draw(ax,p,summary[p]['axis_offset_for_accounted_initializer_episodes'])
    decorate(ax);ax.set_xlabel('Accounted training episodes (including initializer-training budget)')
    ax.set_title('All scheduler policies: 15-seed validation learning curves')
    ax.axvline(89600,color='#999999',ls=':',lw=1)
    ax.text(91000,.08,'Warm-start optimization begins',rotation=90,color='#666666',fontsize=8)
    ax.legend(loc='lower right',frameon=False,fontsize=9)
    fig.text(.5,.012,'Adaptive and warm-none include an 89,600-episode initializer-study budget; they do not start from scratch.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1));save(fig,'all-policies-accounted-training-episodes')
    for p in LABELS:
        fig,ax=plt.subplots(figsize=(7,4.4));draw(ax,p);decorate(ax)
        ax.set_title(LABELS[p]+' — 15-seed mean')
        ax.set_xlabel('Additional training episodes after warm start' if p in ('adaptive','warm_none') else 'Training episodes')
        fig.text(.5,.01,'Shading: ±1 sample SD across seeds; all points use n = 15.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.04,1,1));save(fig,p+'-learning-curve')
    metadata=dict(policy_summary=summary,source_sha256=sources,figure_directory=FIGURES.relative_to(ROOT).as_posix(),
        measurement='Logged deterministic training-validation success; not training-rollout or held-out success.',
        episode_conversion='World steps / 100; 100-step non-collision-terminated episodes, aggregated across the 64 worlds.',
        interpolation='Linear interpolation between recorded validation points onto the common in-range grid; no extrapolation or smoothing.',
        dispersion='One sample standard deviation across 15 seeds, clipped to [0,1] for display only; not a confidence interval.',
        checkpoint_scope='Training trajectories include every logged validation, not just the selected checkpoint.',
        exclusions='Ablation, loss and team-size studies introduce no additional training histories.')
    (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    (OUT/'README.txt').write_text('Learning curves averaged over training seeds 42-56.\n\n'
        'Y-axis is logged validation success, not empirical training-episode success or 500-episode held-out evaluation.\n'
        'Training episodes = world steps / 100, summed across the parallel worlds.\n'
        'Baseline logs join initial and refinement phases without resetting cumulative counts.\n'
        'Baselines validate on 100 batched worlds; adaptive and warm-none use 200.\n'
        'Means use all 15 seeds and stop at the shortest run. No terminal values are carried forward.\n'
        'Adaptive/warm-none runs stop between 107,200 and 174,400 additional episodes; the 15-seed curves stop at 107,200.\n'
        'The accounted-work figure charges 89,600 initializer-study episodes to warm-start methods; this is training work, not an uninterrupted trajectory from the initializer selected checkpoint.\n'
        'Ribbons show one sample SD across seeds, not a bootstrap confidence interval.\n'
        'Linear interpolation is used between logged validation points only. No smoothing or extrapolation is applied.\n'
        'Different objectives, warm starts and validation sets mean this is not an equal-compute causal comparison.\n'
        'Ablation/loss/team transfer use frozen actors and therefore have no separate learning curves.\n'
        'The final-validation CSV reports each run at its own endpoint; these values are not selected-checkpoint held-out results.\n\n'
        'Reproduce: .venv/Scripts/python.exe scripts/plot_scheduler_learning_curves.py\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print('Verified 15 seeds per plotted mean and monotonic within-run episode counts.')


if __name__=='__main__':main()
