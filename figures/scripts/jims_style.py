"""Shared plotting conventions at final print width."""
import gzip
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / 'data/tables'
B = ROOT / 'data/benchmarks'
OUT = ROOT / 'figures/out'
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GREEN, PURPLE = '#105E84','#AB501C','#087861','#775498'
INK, GREY, LIGHT = '#1E303E','#526671','#DBE3E7'
NET, POOL, TREE = 'PD-SP-LG-PPO','Pooled-SP-LG-PPO','PD-SP-MASC'
CL = pd.read_csv(T/'closed_loop.csv').query('fit_label=="deploy"')
F = CL.query('split=="F"')
TEST = pd.read_csv(T/'paired_inference.csv')
TAGS = F.tag.unique().tolist()
POL = [NET,POOL,'Matched-SP-LG-PPO',TREE,'Pooled-SP-MASC','Matched-SP-MASC',
       'LG-PPO-EqBudget','PPO-Lagrangian','A2C','MASC-Cell','Rolling-SPT','FIFO-Fixed']
SEEDS = [1381,2731,4621,6481,8017]
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
 'font.size':8.7,'axes.titlesize':9.4,'axes.titleweight':'bold','axes.titlelocation':'left',
 'axes.labelsize':8.7,'xtick.labelsize':8.4,'ytick.labelsize':8.4,'text.color':INK,
 'legend.fontsize':8.5,'legend.frameon':False,'legend.handlelength':1.85,'legend.handletextpad':.55,
 'legend.columnspacing':1.4,'axes.edgecolor':GREY,'axes.labelcolor':INK,'axes.linewidth':.65,
 'axes.spines.top':False,'axes.spines.right':False,'xtick.color':INK,'ytick.color':INK,
 'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.axisbelow':True,
 'axes.grid':False,'grid.color':LIGHT,'grid.linewidth':.5,'lines.linewidth':1.4,'lines.markersize':4.1,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'shared-inspection',
 'mathtext.fontset':'stixsans','axes.unicode_minus':True,'figure.dpi':120})
def canvas(h,supp=False):
    return plt.figure(figsize=((166 if supp else 174)/25.4,h/25.4))

def save(f,key):
    f.canvas.draw()
    for ext in ['pdf','svg','png']:
        meta={'CreationDate': None, 'ModDate': None} if ext=='pdf' else {'Date':None} if ext=='svg' else None
        f.savefig(OUT/(key+'.'+ext),dpi=600,metadata=meta,facecolor='white')
    plt.close(f)
    print(key, flush=True)

def dot(c=BLUE,m='o',label='',ls='none',open_=False):
    return Line2D([],[],color=c,marker=m,label=label,ls=ls,mfc='white' if open_ else c)

def key(f,handles,n=None,y=1,x=.5):
    f.legend(handles=handles,loc='upper center',bbox_to_anchor=(x,y),ncol=n or len(handles),borderaxespad=.15)

def title(a,s):
    a.set_title(s,pad=5)

def forest(a,ys,names=None):
    a.set_yticks(ys,names if names is not None else [])
    a.set_ylim(max(ys)+.63,min(ys)-.63)
    a.tick_params(axis='y',length=0)
    a.spines.left.set_visible(False)
    a.axvline(0,lw=.85,ls='--',c=GREY,zorder=0)
    a.grid(axis='x',alpha=.75)

def interval(a,y,est,lo,hi,c=BLUE,m='o',sig=None):
    a.hlines(y,lo,hi,color=c,lw=1.05)
    a.plot(est,y,marker=m,color=c,mfc='white' if sig is False else c,ms=4,ls='none',mew=1)
    assert lo<=hi

def line(a,x,y,i,name=None,colors=(BLUE,ORANGE,GREEN,PURPLE),**kw):
    c=colors[i]
    return a.plot(x,y,color=c,marker=['o','s','^','D'][i],mfc='white' if i%2 else c,
                  ms=3.6,ls=['-','--','-.',':'][i],label=name,**kw)[0]

def price_sweep(pol,direction,group='all',split='F'):
    rows=json.loads((ROOT/'data/fixed_states'/(split+'_summary.json')).read_text())
    z=sorted((r['direction_scale'][-1],100*r['changed']/r['states']) for r in rows
             if r['policy']==pol+'_deploy' and r['group']==group and
             (r['direction_scale'][:3]==direction or r['direction_scale'][3]==0))
    assert len(z)==6
    return np.array(z).T
