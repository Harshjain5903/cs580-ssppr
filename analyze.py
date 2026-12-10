"""Regenerate four figures and numerical summaries from completed query files."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
DATA=ROOT/'measurements'
NAMES={'facebook':'Facebook','dblp':'DBLP','youtube':'YouTube','stanford':'Stanford'}
def read(p): return json.loads(p.read_text())
def records(): return [read(p) for p in sorted(DATA.glob('*.json')) if p.name.split('_')[0] in NAMES]
def med(seq): return float(np.median(list(seq)))
def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=170,bbox_inches='tight')
    plt.close(fig)

def analyze():
    rows=records()
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True})
    var=read(DATA/'variance.json')
    vals=np.array(var['values'])
    actual=np.array(var['truth'])
    eps=var['eps']
    variance=vals.var(axis=0,ddof=1)
    ratio=variance/(eps**2/3)
    bias=(vals.mean(axis=0)-actual)/eps
    groups=[1,3,9,27,81]
    miss=[]
    for k in groups:
        batches=vals[:len(vals)//k*k].reshape(-1,k,len(actual))
        miss.append(float((abs(np.median(batches,axis=1)-actual).max(axis=1)>eps).mean()))
    fig,ax=plt.subplots(1,2,figsize=(8.4,2.9),layout='constrained')
    ax[0].scatter(actual,ratio,s=22,color='#176f81')
    ax[0].set(xscale='log',xlabel='Reference PPR of candidate',ylabel='Sample variance / (ε²/3)')
    ax[1].errorbar(actual,bias,yerr=1.96*np.sqrt(variance/len(vals))/eps,fmt='o',ms=3,color='#885525')
    ax[1].axhline(0,color='gray',lw=.8)
    ax[1].set(xscale='log',xlabel='Reference PPR of candidate',ylabel='Mean error / ε (95% intervals)')
    finish(fig,'E2_variance')
    methods=['adaptive','forward','power','mc']
    colors=['#086b7c','#c25b22','#5a51a2','#484848']
    fig,axes=plt.subplots(2,3,figsize=(8.8,4.9),sharex=True,layout='constrained')
    for col,g in enumerate(['dblp','youtube','stanford']):
        sample=[r for r in rows if r['graph']==g]
        axes[0,col].set_title(NAMES[g])
        for j,metric in enumerate(['ops','seconds']):
            ax=axes[j,col]
            for method,color in zip(methods,colors):
                points=[]
                for e in sorted(set(r['eps'] for r in sample),reverse=True):
                    obs=[r[method][metric] for r in sample if r['eps']==e and method in r]
                    if obs: points.append((1/e,med(obs)))
                if points: ax.plot(*zip(*points),marker='o',ms=3,label=method,color=color)
            ax.set(xscale='log',yscale='log')
            if j==1: ax.set_xlabel('1 / ε')
            if col==0: ax.set_ylabel('Median '+('operations' if j==0 else 'seconds'))
    axes[0,0].legend(fontsize=7)
    finish(fig,'E3_tolerance')
    structure=[read(p) for p in DATA.glob('structure_*.json')]
    slopes={}
    fig,axes=plt.subplots(1,3,figsize=(8.8,3),layout='constrained')
    for ax,family,xlab in zip(axes,['directed','regular','star'],['Directed edges m','Regular degree d','Star maximum degree']):
        slopes[family]={}
        for e in [.001,.0001]:
            subset=sorted((r for r in structure if r['family']==family and r['eps']==e),key=lambda r:r['parameter'])
            x=[r['arcs'] if family=='directed' else r['n']-1 if family=='star' else r['parameter'] for r in subset]
            y=[r['metrics']['ops']-r['metrics']['phase1_steps'] for r in subset]
            if len(x)>1:
                slope=float(np.polyfit(np.log(x),np.log(y),1)[0])
                slopes[family][str(e)]=slope
                ax.plot(x,y,'o-',ms=3,label=f'ε={e:g}, slope {slope:.2f}')
        ax.set(xscale='log',yscale='log',xlabel=xlab)
        ax.legend(fontsize=7)
    axes[0].set_ylabel('Phase II + III operations')
    finish(fig,'E4_structure')
    fig,axes=plt.subplots(1,2,figsize=(8.4,3),layout='constrained')
    ablations={}
    for j,(g,label) in enumerate(NAMES.items()):
        sub=sorted((r for r in rows if r['graph']==g and 'uniform' in r),key=lambda r:r['source_index'])
        if not sub:continue
        x=np.linspace(j-.17,j+.17,len(sub))
        ab=[r['uniform']['ops']/r['adaptive']['ops'] for r in sub]
        scale=[r['adaptive']['ops']/r['bound_scale'] for r in sub]
        ablations[g]=dict(median_ratio=med(ab),min_ratio=min(ab),max_ratio=max(ab),median_normalized=med(scale))
        for ax,y in zip(axes,[ab,scale]):
            ax.scatter(x,y,s=10,alpha=.6,color='#147389')
            ax.plot([j-.22,j+.22],[med(y)]*2,color='black',lw=1.4)
    axes[0].axhline(1,ls=':',color='gray')
    for ax in axes:
        ax.set_xticks(range(4),list(NAMES.values()))
        ax.set_yscale('log')
    axes[0].set_ylabel('Uniform / adaptive operations')
    axes[1].set_ylabel('Adaptive operations / theorem scale')
    finish(fig,'E5_adaptivity')
    summary=dict(variance_max_ratio=float(ratio.max()),bias_max_eps=float(abs(bias).max()),
                 groups=groups,batch_fail_rates=miss,slopes=slopes,ablations=ablations)
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
    return rows,summary
if __name__=='__main__': analyze()
