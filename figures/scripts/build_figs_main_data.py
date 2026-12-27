"""Seven quantitative figures in the main article."""
from jims_style import *

def F2():
    f=canvas(51.5)
    df=pd.read_csv(T/'inspection_accounting.csv')
    specs=[('reads_per_weld','a   Reads per weld',1,(5,44),[10,20,30,40]),
           ('yield','b   Pooled yield (%)',100,(83,101.6),[85,90,95,100]),
           ('output','c   Output per 480 s',1,(7.25,29.9),[10,15,20,25])]
    for j,(metric,title,k,limits,ticks) in enumerate(specs):
        x0=9.2+53.2*j
        a=axis(f,x0,14.4,42.4,26)
        head(f,x0-.65,10.02,title)
        for i,p in enumerate((FREE,NET)):
            r=df[(df.policy==p)&(df.metric==metric)].sort_values('budget')
            assert r.budget.tolist()==[8,16,32,64]
            c=[GREY,BLUE][i]
            y=r.estimate.to_numpy()*k
            a.errorbar(np.arange(4),y,yerr=np.vstack((y-r.lo*k,r.hi*k-y)),c=c,lw=1.34,
                       marker=['D','o'][i],ls=['--','-'][i],ms=[4.55,3.89][i],mew=.9,mfc=[WHITE,c][i],
                       capsize=2.48,elinewidth=.83,zorder=i+3)
        a.set(xticks=range(4),xticklabels=['8','16','32','64'],yticks=ticks,ylim=limits,xlim=(-.24,3.22))
        a.grid(axis='y')
    key(f,[glyph(GREY,'D','Unpriced network','--',True),glyph(BLUE,'o','Feedback network','-')],80,3.21)
    note(f,80,49.22,'Read limit per order',align='center')
    save(f,'F2')

def F3():
    f=canvas(51.5)
    for j,(metric,title,limits,ticks) in enumerate([
        ('D','a   Conforming delivery',(.365,1.054),[.4,.6,.8,1]),
        ('reads','b   Reads per order',(1.9,24.55),[5,10,15,20]),
        ('busy_D','c   Fluid output per 480 s',(15.21,38.8),[20,25,30,35])]):
        x=9.3+53*j
        a=axis(f,x,14.4,42.4,26)
        head(f,x-.9,10.02,title)
        band(a,'budget_norm.csv',metric,False)
        a.set(yticks=ticks,ylim=limits)
    key(f,objectives(),80,3.2)
    note(f,80,49.22,'Read limit per order',align='center')
    save(f,'F3')

def F6():
    f=canvas(93.5)
    ys=np.arange(16)+np.repeat([0,.46,.92,1.38],[7,4,4,1])
    rows=TEST.query('family=="J2_primary" and split=="F"')
    for col,(left,p,metric) in enumerate(((18.9,TREE,'Q'),(53.5,TREE,'Y'),(90.8,POOL,'Q'),(125.2,POOL,'Y'))):
        a=axis(f,left,13.8,31.65,66.34)
        rowaxis(a,ys,TAGS if col==0 else None,True,(7,11,15))
        for y,r in zip(ys,pair(rows,metric,p).itertuples()):
            interval(a,y,r.delta,*json.loads(r.percentile95),[BLUE,PURPLE][col//2],['o','s'][col//2],r.p_holm<.05)
        a.set(xlim=(-2.16,2.56) if metric=='Q' else (-6.97,1.93),
              xticks=[-2,0,2] if metric=='Q' else [-6,-3,0,1])
        note(f,left+15.825,10,'ΔQ per 480 s' if metric=='Q' else 'ΔY (pp)',align='center',size=8.7,bold=True)
    for x,t in ((51.9,'a   Feedback network − feedback tree'),(123.9,'b   Feedback − fixed price, same network')):
        head(f,x,3.3,t,align='center',col=BLUE if x<60 else PURPLE)
    key(f,[glyph(INK,'o','Filled, Holm p < 0.05'),glyph(INK,'s','Open, unresolved',open_=True)],88.8,90.32)
    save(f,'F6')

def F7():
    f=canvas(64.5)
    head(f,1,3.2,'a   Fixed order states')
    head(f,73,3.2,'b   Paired shifts')
    a=axis(f,13.08,14.65,47.25,37.08)
    a.axvspan(1,2.07,fc=PALE)
    counter(a,True,value=1,c=SLATE)
    for i,p in enumerate(('MASC','LG-PPO')):
        x,y=price_sweep(p,(1,1,1))
        a.plot(x,y,color=[ORANGE,BLUE][i],marker=['^','o'][i],ls=['--','-'][i],
               mfc=[WHITE,BLUE][i],ms=[5.1,3.52][i],mew=.85,zorder=i+3)
    a.set(xlim=(-.08,2.08),ylim=(-5,107),yticks=[0,25,50,75,100],xticks=[0,.5,1,1.5,2],
          xticklabels=['0','0.5','1','1.5','2'],ylabel='Actions changed (%)',xlabel='Fraction of price caps')
    a.grid(axis='y')
    key(f,[glyph(BLUE,'o','Network','-'),glyph(ORANGE,'^','Tree','--',True)],34.4,9.24)
    a=axis(f,87,14.65,70,37.08)
    tags=['busy8','busy64','slow','ref11']
    rowaxis(a,range(4),tags,True,(1,2,3))
    rows=TEST.query('family=="J2a_cross" and metric=="Q"')
    cs=[BLUE,ORANGE,GREEN]
    ms=['o','s','^']
    assert len(rows)==12
    for r in rows.itertuples():
        pieces=json.loads(r.terms)
        j=2 if len(pieces)==4 else int(pieces[0][1][-1])
        interval(a,tags.index(r.case)+.249*(j-1),r.delta,*json.loads(r.percentile95),cs[j],ms[j],r.p_holm<.05)
    a.set(xlabel='ΔQ per 480 s',xlim=(-2.22,.57),xticks=[-2,-1.5,-1,-.5,0,.5])
    key(f,[glyph(c,m,t) for c,m,t in zip(cs,ms,['Action','Priority','Interaction'])],118,9.24)
    save(f,'F7')

def F8():
    f=canvas(57.4)
    d=pd.read_csv(T/'campaign_accounting.csv').set_index(['window','metric'])
    assert d.index.is_unique
    g=pd.read_csv(T/'campaign_tradeoff.csv')
    head(f,1,3.55,'a   Balance at 960 s')
    head(f,55.2,3.55,'b   Mean WIP')
    head(f,106.8,3.55,'c   Break-even cost')
    a=axis(f,19.6,9.8,31.65,34.23)
    x=[sum(d.loc[(str(i),v),'difference'] for i in (1,2)) for v in ('welded','terminated')]
    x.append(d.loc[('2','unfinished'),'difference'])
    assert abs(sum(x))<1e-8
    a.barh([2,1,0],x,color=[SLATE,ORANGE,BLUE],height=.49)
    a.set(yticks=range(3),yticklabels=['Open','Terminated','Welded'],xlim=(-22,22),xticks=[-20,0,20],xlabel='Change in orders')
    a.tick_params(axis='y',length=0,pad=1.7)
    a.spines.left.set_visible(False);a.axvline(0,c=INK,lw=.66)
    a.grid(axis='x')
    a=axis(f,67.8,9.8,31.62,34.23)
    rowaxis(a,range(3),['1','2','3'])
    for j in range(3):
        r=d.loc[(str(j+1),'mean_wip')]
        interval(a,j,r.difference,r.lo,r.hi,BLUE,ms=4.21)
    a.set(xlim=(-27.4,2.8),xticks=[-25,-15,-5,0],ylabel='Window',xlabel='Change in orders')
    a=axis(f,119.6,9.8,38,34.23)
    a.fill_between(g.termination_per_module,g.lo,g.hi,color='#CFE5F8',lw=0)
    a.plot(g.termination_per_module,g.value_per_order_minute,color=BLUE,lw=1.38)
    a.set(xticks=[0,.5,1,1.5,2],xticklabels=['0','0.5','1','1.5','2'],xlim=(0,2.01),ylim=(0,.058),
          yticks=[0,.01,.02,.03,.04,.05],yticklabels=['0','.01','.02','.03','.04','.05'],
          xlabel='Termination cost / value',ylabel='h / v (per order-min)')
    a.text(.08,.047,'Feedback',color=BLUE,fontsize=8.2,weight='bold')
    a.text(1.92,.005,'Fixed price',color=PURPLE,ha='right',fontsize=8.2,weight='bold')
    a.grid(axis='y')
    save(f,'F8')

def F9():
    f=canvas(58.5)
    head(f,1.12,3.31,'a   Feedback network')
    head(f,83,3.31,'b   Fixed prices under bias and a surge')
    tags=['ref00','ref10','ref01','ref11']
    a=axis(f,13.11,15.14,57.08,30.01)
    b=axis(f,91.71,15.14,65.06,30.01)
    for ax in [a,b]:
        ax.grid(axis='y')
        counter(ax,value=85)
        ax.set(ylim=(70,86.4),yticks=[70,75,80,85])
    for j,d in enumerate((F,pd.read_csv(T/'calibration.csv').query('reference_calibration==False'))):
        rows=d[(d.policy==NET)&d.tag.isin(tags)]
        assert len(rows)==(4 if j==0 else 2)
        for r in rows.itertuples():
            i=tags.index(r.tag)
            u=i if i<2 else i+.117*(2*j-1)
            lo,hi=np.array(json.loads(r.Y_ci))*100
            c=[BLUE,ORANGE][j]
            a.errorbar(u,100*r.Y,yerr=[[100*r.Y-lo],[hi-100*r.Y]],marker=['o','s'][j],ms=4.11,
                       mfc=[c,WHITE][j],capsize=2.01,c=c,lw=.94)
    a.set(xlim=(-.46,3.44),xticks=range(4),xticklabels=tags,ylabel='Pooled yield (%)',xlabel='Reference condition')
    a.axvline(1.5,color=LIGHT,lw=.72)
    key(f,[glyph(BLUE,'o','Updated'),glyph(ORANGE,'s','Ignored',open_=True)],42,9.8)
    d=pd.read_csv(T/'pareto_cloud.csv').query('split=="F" and grid!="PD" and tag=="ref11"')
    handles=[]
    for i,eng in enumerate(('LG-PPO','MASC')):
        r=d[d.engine==eng]
        good=r[r.L_total>0]
        missing=len(r)-len(good)
        assert len(r)==120 and missing==[72,82][i]
        label=['Network','Tree'][i]
        c=[BLUE,ORANGE][i];m=['o','^'][i]
        b.scatter(good.Q,good.Y*100,s=[12,16][i],facecolors='none',edgecolors=c,lw=.76,marker=m)
        handles.append(glyph(c,m,label,open_=True))
    b.set(xticks=[8,12,16,20,22],xlim=(7.17,23.09),xlabel='Output per 480 s',ylabel='Pooled yield (%)')
    key(f,handles,124,9.8)
    save(f,'F9')

def F10():
    f=canvas(83)
    rows=TEST.query('family=="J3_capacity" and metric=="Q"')
    mat=np.full((2,12,4),np.nan)
    sig=np.zeros_like(mat,dtype=bool)
    for r in rows.itertuples():
        t=json.loads(r.terms)
        _,gap,p,cap,pol=t[0][1]
        loc=['12','8'].index(gap),POL.index(pol),{('3','111'):0,('4','111'):1,('3','211'):2,('3','121'):3}[p,cap]
        assert np.isnan(mat[loc])
        mat[loc]=r.delta
        sig[loc]=r.p_holm<.05
    assert np.isfinite(mat).all() and sig.sum()==89 and (mat==0).sum()==2
    breaks=[-10,-5,-2,-.5,0,.5,2,5,10]
    cm=mpl.colors.ListedColormap(['#8D3210','#B6420C','#E7955E','#FAE0C9','#DFEFFB','#8ABEDD','#2469A6','#164675'])
    norm=mpl.colors.BoundaryNorm(breaks,cm.N)
    for i,x in enumerate((31.79,96.93)):
        a=axis(f,x,15.83,61.88,50.1)
        a.set(xlim=(-.5,3.5),ylim=(11.5,-.5),xticks=range(4),xticklabels=['2 → 3','3 → 4','+ probe','+ robot'],
              yticks=range(12),yticklabels=POL if i==0 else [])
        a.xaxis.tick_top()
        a.tick_params(length=0,pad=1.8)
        for s in a.spines.values():s.set_visible(False)
        for j,k in np.ndindex((12,4)):
            v=mat[i,j,k]
            bg=cm(norm(v)) if v!=0 else PALE
            fg=WHITE if norm(v) in (0,1,6,7) else INK
            a.add_patch(Rectangle((k-.49,j-.47),.98,.94,fc=bg,ec='none'))
            if v==0:
                a.plot([k-.117,k+.117],[j,j],lw=.93,c=fg)
            else:
                a.plot(k,j,marker='^' if v>0 else 'v',ms=4.23,c=fg,mfc=fg if sig[i,j,k] else 'none',mew=.87)
        for y in [2.5,5.5,8.5]:a.axhline(y,c=WHITE,lw=1.48)
        a.axvline(1.5,c=WHITE,lw=1.94)
        head(f,x+30.94,2.88,['a   12 s mean arrival gap','b   8 s mean arrival gap'][i],align='center')
        for dx,s in ((15.47,'Pallets'),(46.4,'Stations')):note(f,x+dx,7.86,s,col=GREY,align='center')
    bar=f.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cm),cax=axis(f,43.4,69.65,103.8,2.53),
                   orientation='horizontal',ticks=breaks)
    bar.ax.set_xticklabels([str(v).replace('-','−') for v in breaks])
    bar.set_label('ΔQ per 480 s',labelpad=1.7)
    bar.ax.tick_params(length=1.44,pad=1.42)
    key(f,[glyph(INK,'^','Increase'),glyph(INK,'v','Decrease'),glyph(INK,'^','Unresolved',open_=True)],15.86,75.17,1,labelspacing=.49,handlelength=1.18)
    save(f,'F10')

if __name__=='__main__':
    draw({func.__name__:func for func in (F2,F3,F6,F7,F8,F9,F10)})
