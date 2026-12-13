"""Common physical sizes, colors, labels and reproducible exports for the paper."""
from pathlib import Path
from functools import lru_cache
import gzip
import json
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter

ROOT=Path(__file__).resolve().parents[2]
T=ROOT/'data/tables'
B=ROOT/'data/benchmarks'
OUT=ROOT/'figures/out'
OUT.mkdir(exist_ok=True)
BLUE,GREEN,ORANGE,PURPLE='#1966AB','#007F78','#BE5216','#745399'
INK,GREY,SLATE,LIGHT='#183044','#4E6577','#73899D','#DCE5EC'
PALE,ICE,CREAM,WHITE='#F3F6F9','#E3F0FB','#FAE9DF','#FFFFFF'
NET,POOL,TREE,FREE='PD-SP-LG-PPO','Pooled-SP-LG-PPO','PD-SP-MASC','LG-PPO-EqBudget'
POL=[NET,POOL,'Matched-SP-LG-PPO',TREE,'Pooled-SP-MASC','Matched-SP-MASC',
     FREE,'PPO-Lagrangian','A2C','MASC-Cell','Rolling-SPT','FIFO-Fixed']
TAGS=['light8','light16','busy8','busy16','busy32','busy64','overload16',
      'cv16','cv32','burst','slow','ref00','ref01','ref10','ref11','campaign']
SEEDS=[1381,2731,4621,6481,8017]
CL=pd.read_csv(T/'closed_loop.csv').query('fit_label=="deploy"')
F=CL.query('split=="F"')
TEST=pd.read_csv(T/'paired_inference.csv')
assert set(F.tag)==set(TAGS) and len(F)==len(TAGS)*len(POL)
mpl.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
 'font.size':8.6,'axes.titlesize':9.15,'axes.titleweight':'bold','axes.titlelocation':'left',
 'axes.labelsize':8.6,'xtick.labelsize':8.2,'ytick.labelsize':8.2,'text.color':INK,
 'legend.fontsize':8.45,'legend.frameon':False,'legend.handlelength':1.8,
 'legend.handletextpad':.52,'legend.columnspacing':1.55,'legend.borderpad':.12,
 'legend.borderaxespad':.1,'axes.edgecolor':GREY,'axes.labelcolor':INK,'axes.linewidth':.59,
 'axes.spines.top':False,'axes.spines.right':False,'xtick.color':INK,'ytick.color':INK,
 'xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.major.pad':2.5,'ytick.major.pad':2.45,
 'axes.axisbelow':True,'axes.labelpad':2.8,'grid.color':LIGHT,'grid.linewidth':.49,
 'lines.linewidth':1.27,'lines.markersize':4.2,'lines.solid_capstyle':'round',
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'inspection-time',
 'mathtext.fontset':'stixsans','axes.unicode_minus':True,'figure.dpi':144,'pdf.compression':7})
def canvas(h,supp=False):
    return plt.figure(figsize=((166 if supp else 160)/25.4,h/25.4))

def axis(f,left,top,width,height,**kw):
    w,h=f.get_size_inches()*25.4
    return f.add_axes([left/w,1-(top+height)/h,width/w,height/h],**kw)

def note(f,x,y,s,size=8.6,bold=False,col=INK,align='left',**kw):
    w,h=f.get_size_inches()*25.4
    return f.text(x/w,1-y/h,s,ha=align,va='center',fontsize=size,color=col,
                  fontweight='bold' if bold else 'normal',**kw)

def head(f,x,y,s,**kw):
    return note(f,x,y,s,size=9.2,bold=True,**kw)

def key(f,handles,x,y,ncol=None,**kw):
    w,h=f.get_size_inches()*25.4
    return f.legend(handles=handles,loc='center',bbox_to_anchor=(x/w,1-y/h),ncol=ncol or len(handles),**kw)

def glyph(c,m,label,ls='none',open_=False,**kw):
    return Line2D([],[],color=c,marker=m,label=label,ls=ls,mfc=WHITE if open_ else c,**kw)

def counter(a,vert=False,c=GREY,value=0,style=(0,(3,2))):
    func=a.axvline if vert else a.axhline
    return func(value,lw=.77,linestyle=style,color=c,zorder=1)

def rowaxis(a,y,labels=None,zero=True,boundaries=()):
    y=np.array(y)
    a.set_yticks(y,labels if labels is not None else [])
    a.set_ylim(max(y)+.62,min(y)-.62)
    a.tick_params(axis='y',length=0,pad=3)
    a.spines.left.set_visible(False)
    if zero:counter(a,True)
    for j in boundaries:a.axhline((y[j]+y[j-1])/2,c=LIGHT,lw=.63,zorder=0)
    a.grid(axis='x',alpha=.67)

def interval(a,y,x,lo,hi,c=BLUE,m='o',filled=True,ms=4.12,lw=1.02,z=3):
    if not (np.isfinite([y,x,lo,hi]).all() and hi>=lo):
        raise ValueError((x,lo,hi))
    a.plot([lo,hi],[y,y],c=c,lw=lw,zorder=z)
    a.plot([x],[y],c=c,marker=m,ms=ms,mew=.93,mfc=c if filled else WHITE,ls='none',zorder=z+1)

def pair(d,metric,test=None):
    rows=d[d.metric==metric]
    if test is not None:rows=rows[rows.terms.map(lambda v:json.loads(v)[1][1][3]==test)]
    rows=rows.set_index('case')
    assert rows.index.is_unique and set(rows.index)==set(TAGS)
    return rows.loc[TAGS]

def band(a,tag,metric,labelled=True):
    res=pd.read_csv(B/tag)
    for j,objective in enumerate(('J','D')):
        sub=res.query('obj==@objective').sort_values('B')
        assert len(sub)==10
        a.plot(sub.B,sub[metric],ls=['--','-'][j],c=(ORANGE,GREEN)[j],marker=['s','o'][j],
               ms=[4.7,3.05][j],lw=1.18,mew=[.82,.51][j],mfc=[WHITE,GREEN][j],zorder=3+j)
    a.set(xticks=[4,12,16,24,32,40],xlim=(2.3,41.7))
    if labelled:a.set_xlabel('Read limit')
    a.grid(axis='y')

def objectives():
    return [glyph(GREEN,'o','Maximize conforming delivery','-'),
            glyph(ORANGE,'s','Maximize release','--',True)]

@lru_cache(None)
def sampled(split):
    return json.loads((ROOT/'data/fixed_states'/(split+'_summary.json')).read_text())

def price_sweep(policy,direction,group='all',split='F',field='changed'):
    rows=sampled(split)
    pairs=sorted((r['direction_scale'][-1],100*r[field]/r['states']) for r in rows
                 if r['policy']==policy+'_deploy' and r['group']==group and
                 (r['direction_scale'][:3]==list(direction) or r['direction_scale'][3]==0))
    assert len(pairs)==6
    return np.array(pairs).T

def save(f,number):
    f.canvas.draw()
    renderer=f.canvas.get_renderer()
    box=f.get_window_extent(renderer)
    for t in f.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip(): continue
        b=t.get_window_extent(renderer)
        if b.xmin<box.xmin-.65 or b.ymin<box.ymin-.65 or b.xmax>box.xmax+.65 or b.ymax>box.ymax+.65:
            raise ValueError((number,'Out of bounds',t.get_text(),b.bounds,box.bounds))
    for ext in ('pdf','svg','png'):
        meta={'CreationDate':None,'ModDate':None} if ext=='pdf' else {'Date':None} if ext=='svg' else None
        f.savefig(OUT/(number+'.'+ext),dpi=600,metadata=meta,facecolor='white')
    print(number,flush=True)
    plt.close(f)

def draw(plots):
    for name in sys.argv[1:] or plots:
        plots[name]()
