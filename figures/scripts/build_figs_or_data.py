"""Quantitative figures in Online Resource 1."""
from jims_style import *

def S1():
    f=canvas(116,True)
    key(f,objectives(),83,3)
    data=pd.read_csv(B/'j_tail.csv')
    assert len(data)==103 and data.failprob.min()>0
    specs=[('D','a   Conforming delivery',(.795,1.022)),('J','b   Release',(.856,1.017)),
           ('reads','c   Readings per order',(1.3,21.6)),('busy_D','d   Fluid output per 480 s',(17.6,41.7)),
           ('failprob','e   Log release failure (base 10)',( -36,1)),('tail','f   Readings under the release objective',(1.72,3.71))]
    for j,(m,label,limits) in enumerate(specs):
        x=11.1+(j%2)*82.6
        y=15.2+(j//2)*34
        a=axis(f,x,y,69.3,21.76)
        head(f,x-.58,y-4.62,label)
        if j<4:
            band(a,'budget_cell2.csv',m,False)
        else:
            values=np.log10(data.failprob) if j==4 else data.reads
            a.plot(data.B,values,c=ORANGE,marker='s',mfc=WHITE,markevery=[0,12,25,38,51,64,77,90,102],ms=3.9)
            a.set(xlim=(-.45,106.49),xticks=[2,20,40,60,80,104],xlabel='Read limit')
            a.grid(axis='y')
        a.set_ylim(*limits)
        if j==4: a.set_yticks([-30,-20,-10,0])
    save(f,'S1')

def tile(a,mat,lim,palette,miss=True):
    cm=mpl.colors.LinearSegmentedColormap.from_list('gap',palette)
    im=a.pcolormesh(np.ma.masked_invalid(mat),vmin=lim[0],vmax=lim[1],cmap=cm,
                    edgecolors=WHITE,linewidth=.36,antialiased=False)
    a.set(xlim=(0,mat.shape[1]),ylim=(mat.shape[0],0))
    if miss:
        for r,c in zip(*np.nonzero(np.isnan(mat))):
            a.add_patch(Rectangle((c+.016,r+.019),.968,.962,edgecolor='#8497A8',facecolor='#F3F5F8',hatch='//',lw=.34))
    if lim[0] < 0 < lim[1]:
        # Keep direction legible across the diverging scale, including in grayscale.
        for mark,mask in [('^',mat>0),('v',mat<0),('_',mat==0)]:
            y,x=np.nonzero(mask)
            rgb=im.to_rgba(mat[y,x])[:,:3]
            lum=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)@np.array([.2126,.7152,.0722])
            for light,fg in ((False,'#0F2233'),(True,WHITE)):
                ok=(lum<.183)==light
                a.plot(x[ok]+.5,y[ok]+.5,linestyle='none',marker=mark,
                       markersize=2.82 if mark!='_' else 3.25,markeredgewidth=.8 if mark=='_' else .32,
                       color=fg)
    for spine in a.spines.values():spine.set_visible(False)
    a.tick_params(length=0,pad=1.84)
    return im

def S2():
    f=canvas(192,True)
    keys=['case','beta','b','B']
    def gaps(fname,g):
        d=pd.read_csv(B/(fname+'.csv'))
        if 'omega' in d:d=d[d.omega==0]
        assert d.G.eq(g).all() and np.allclose(d.gapD_pp,100*(d.D12-d.D21),rtol=0,atol=2e-9)
        return d.set_index(keys).gapD_pp.sort_index()
    p,q,r=[gaps(file,n) for file,n in [('b1',101),('b1_fine',151),('b1_G251',251)]]
    assert (len(p),len(q),len(r))==(290,80,11)
    assert r.index.isin(q.index).all() and q.index.isin(p.index).all()
    cmap=[ORANGE,'#FDFCF9',BLUE]
    names={'sensor':'Sensor','fragile':'Fragile','spread_sensor_equal':'Noise, equal limits',
           'spread_sensor_prop':'Noise, scaled limits','spread_snr_equal':'SNR, equal limits','spread_snr_prop':'SNR, scaled limits'}
    head(f,.7,3,'a   Two slots, G = 101')
    note(f,78,3,'Order effect (pp)',align='right')
    for i,(case,label) in enumerate(names.items()):
        x=16.32+53.77*(i%3);y=13.2+(i//3)*39.43
        v=p.loc[case].unstack()
        a=axis(f,x,y,39.23,29.51)
        im=tile(a,v.to_numpy(),(-15,15),cmap)
        a.set(yticks=np.arange(len(v))+.5,yticklabels=[f'{s:.1f}' for s in v.index.get_level_values('b')],
              xticks=np.arange(5)+.5,xticklabels=[str(i) for i in v.columns])
        a.axhline(len(v)/2,c=INK,lw=.71)
        for j,t in enumerate(('0.85','0.90')):
            note(f,x-10.92,y+7.375+14.75*j,t,align='center',col=GREY,rotation=90,size=8.23)
        note(f,x+19.51,y-2.97,str(i+1)+'   '+label,bold=True,align='center',size=8.6)
    bar=f.colorbar(im,cax=axis(f,81.32,1.69,69.24,2.14),orientation='horizontal',ticks=[-15,0,15])
    bar.ax.tick_params(length=1.33,pad=.99)
    # All common points, including cases outside the largest absolute effects.
    head(f,.62,91,'b   Change from G = 101 (pp)')
    delta=(q-p.loc[q.index]).unstack()
    finer=(r-p.loc[r.index]).unstack().reindex_like(delta)
    assert np.isfinite(finer).sum().sum()==11 and max(delta.abs().max().max(),finer.abs().max().max())<2
    idx=sorted(delta.index,key=lambda k:(list(names).index(k[0]),k[1],k[2]))
    labels=[f'{list(names).index(c)+1}      {b:.1f}    {beta:.2f}' for c,beta,b in idx]
    for j,v in enumerate((delta.loc[idx],finer.loc[idx])):
        x=29.63+59.97*j
        a=axis(f,x,99.57,56.43,48.9)
        m=tile(a,v.to_numpy(),(-2,2),cmap)
        a.set(yticks=np.arange(len(v))+.5,yticklabels=labels if not j else [],
              xticks=np.arange(5)+.5,xticklabels=[str(i) for i in v.columns])
        for k in range(1,len(v)):
            if v.index[k-1][0]!=v.index[k][0]:a.axhline(k,c=SLATE,lw=.48)
        note(f,x+28,96.35,['G = 151','G = 251'][j],align='center',bold=True)
    note(f,27.93,96.35,'Case     b       β',align='right',size=8.32)
    bar=f.colorbar(m,cax=axis(f,149.61,99.84,2.38,48.25),ticks=[-2,-1,0,1,2])
    head(f,.62,157.02,'c   Three slots, gain over the best fixed sequence (pp)')
    for j,name in enumerate(('sensor_b0.8_G101','spread_G71')):
        v=json.loads((B/('b2_'+name+'.json')).read_text())
        st,dy=(np.max(list(v[k].values()),axis=0) for k in ('static','dynamic'))
        gain=100*(dy-st)
        xx=np.arange(len(st))
        a=axis(f,13+j*82.04,165.76,68.91,15.43)
        a.vlines(xx,0,gain,lw=1.03,color=SLATE)
        a.plot(xx,gain,ls='none',marker='o',ms=3.17,c=BLUE)
        a.set(ylim=(-.00135,.0111),yticks=[0,.005,.01],xlim=(-.32,len(st)-.68),
              xticks=np.arange(0,len(st),2),xlabel='Read limit')
        note(f,13+j*82.04,161.61,['Sensor, G = 101','Spread, G = 71'][j],bold=True)
        a.grid(axis='y')
    save(f,'S2')

def S3():
    f=canvas(54.7,True)
    d=pd.read_csv(B/'e3b_lot_drift_counts.csv').groupby(['mode','mu']).sum(numeric_only=True)
    legend=[]
    for i,t in enumerate(('a   Conforming per 100','b   Welded per 100','c   Pooled yield (%)')):
        a=axis(f,8.3+i*55.24,15.06,45.35,28.22)
        head(f,7.25+i*55.24,10.29,t)
        for j,(mode,name,c,m,ls) in enumerate(zip(('oracle','iid','gate','anticip'),
                 ('Known mean','Nominal prior','Final gate only','Before installation'),
                 (GREEN,GREY,ORANGE,BLUE),('^','D','s','o'),('-.',':','--','-'))):
            sub=d.loc[mode]
            y=[sub.qualified/sub.orders,sub.delivered/sub.orders,sub.qualified/sub.delivered][i]
            assert (sub.orders==8000).all()
            obj=a.plot(sub.index,100*y,label=name,color=c,marker=m,ls=ls,ms=(5.7,4.47,4.16,3.42)[j],
                       mfc=WHITE if j!=3 else c,lw=1.15,mew=.85,zorder=j+2)[0]
            if not i:legend.insert(0,obj)
        if i==2:counter(a,value=85)
        a.set(xlim=(-.04,.79),xticks=[0,.25,.5,.75],xticklabels=['0','0.25','0.5','0.75'],
              ylim=[(15,69),(15,69),(77.1,90.4)][i],yticks=[20,30,40,50,60] if i<2 else [78,81,85,88])
        a.grid(axis='y')
    note(f,83,52,'Lot mean / prior standard deviation',align='center')
    key(f,legend,83,3.42)
    save(f,'S3')

def S4():
    f=canvas(139,True)
    colors=[BLUE,ORANGE,GREEN,PURPLE,GREY]
    marks='os^Dx'
    key(f,[glyph(c,m,str(n),'-',j%2==1) for j,(c,m,n) in enumerate(zip(colors,marks,SEEDS))],86,3.4)
    def drawcurve(a,k,x,y,sub=1):
        a.plot(x,y,c=colors[k],marker=marks[k],mfc=WHITE if k%2 else colors[k],
               markevery=(k%sub,sub),ms=3.13,lw=.89,mew=.71)
    head(f,.48,10.21,'a   Conforming deliveries per training episode')
    for j,(rec,title) in enumerate(zip(('full','no_switch','old_sampler','no_anchor','no_curriculum','price_blind','lg','a2c'),
                    ('Full','No redraw','Mixture','No anchor','No ramp','Hidden fees','Unpriced PPO','A2C'))):
        x=9.65+j%4*39.85;y=20.78+j//4*35.45
        a=axis(f,x,y,33.67,23.37)
        note(f,x+16.83,y-3.78,title,align='center',bold=True)
        for k,sd in enumerate(SEEDS):
            d=pd.read_csv(ROOT/f'models/training_curves/{rec}_{sd}.csv.gz')
            g=d.groupby((d['update']-1)//300)[['qualified','ended']].sum()
            assert len(g)==6
            drawcurve(a,k,300*(1+g.index),g.qualified/g.ended)
        a.set(xlim=(210,1900),ylim=(-.056,1.04),yticks=[0,.5,1],xticks=[300,900,1800],yticklabels=['0','0.5','1'] if not j%4 else [])
        a.grid(axis='y')
    note(f,85,88.25,'Updates completed',align='center')
    head(f,.48,95.33,'b   Unpriced initialization')
    head(f,110.43,95.33,'c   Whole-cell training')
    for j,m in enumerate(('qualification','conformance','shifts')):
        x=10.31+j*55.12
        a=axis(f,x,105,43.11,22.49)
        note(f,x+21.56,101.17,['Release fraction','Conforming fraction','Shifts (thousands)'][j],align='center',bold=True)
        for k,sd in enumerate(SEEDS):
            if j<2:
                z=pd.read_csv(ROOT/f'data/warm/cell_full_{sd}.csv')
                blocks=(z['update']-1)//20
                total=(z[m]*z.completed).groupby(blocks).sum()/z.completed.groupby(blocks).sum()
                drawcurve(a,k,z.environment_steps.groupby(blocks).max()/1e6,total,3)
            else:
                with gzip.open(ROOT/f'models/training_curves/collector_{sd}.json.gz','rt') as fp:
                    z=pd.DataFrame(json.load(fp)['history'])
                assert z.optimized_decisions.sum()==8294400
                drawcurve(a,k,z.optimized_decisions.cumsum()/1e6,z.shifts.cumsum()/1e3,20)
        if j==2:a.set(xticks=[0,2,4,6,8],xlim=(0,8.6),ylim=(0,27),xlabel='Decisions (millions)')
        else:a.set(xticks=[0,1,2],xlim=(0,2.78),ylim=(-.04,1.05),yticks=[0,.5,1],xlabel='Steps (millions)')
        a.grid(axis='y')
    save(f,'S4')

def S5():
    f=canvas(123,True)
    dirs=['I','T','W','IT','IW','TW','ITW']
    expected=(20000,2432,10936)
    head(f,49.43,3.15,'a   Network',align='center')
    head(f,128.23,3.15,'b   Tree',align='center')
    for col in range(4):
        x=12.65+38.24*col+(2.35 if col>=2 else 0)
        note(f,x+17.11,8.97,['Action changed','Abandoned'][col%2],bold=True,align='center')
        for j,grp in enumerate(('all','root','reread')):
            engine=('LG-PPO','MASC')[col//2]
            values=[]
            for name in dirs:
                bounds,v=price_sweep(engine,[int(i in name) for i in 'ITW'],grp,field=('changed','aborted')[col%2])
                values.append(v[1:])
            assert all(r['states']==expected[j] for r in sampled('F') if r['group']==grp)
            y=16.97+j*30.43
            a=axis(f,x,y,34.23,23.76)
            im=tile(a,np.array(values),(0,100),['#F3F7FB','#99C6EA','#125699'])
            a.set(yticks=np.arange(7)+.5,yticklabels=dirs if col==0 else [],
                  xticks=np.arange(5)+.5,xticklabels=['.25','.5','1','1.5','2'] if j==2 else [])
            a.axvline(3,c=INK,lw=.9)
            if col==0:note(f,x,y-2.91,['All states','Unread first slot','Reread feasible'][j]+' ('+f'{expected[j]:,}'+')',size=8.35,col=GREY)
    note(f,88,109.81,'Fraction of the selected price caps',align='center')
    bar=f.colorbar(im,cax=axis(f,49,114.25,78,2.18),orientation='horizontal',ticks=[0,25,50,75,100])
    bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:.0f}%'))
    bar.ax.tick_params(length=1.58,pad=1.2)
    save(f,'S5')

def S6():
    f=canvas(151,True)
    tw=pd.read_csv(T/'two_way_seed_shift.csv').query('metric=="Q"')
    ind=pd.read_csv(T/'individual_fits_two_way_absolute.csv').query('family=="J2" and policy_or_recipe==@NET and metric=="Q"').set_index('case')
    bench=F[F.policy==NET].set_index('tag')
    def estimates(a,y,u,v,ci):
        points=np.asarray(json.loads(u['per_seed']))
        assert len(points)==5 and np.isclose(points.mean(),u['mean'])
        for k,x in enumerate(points):
            a.plot(x,y-.313+.044*k,'o',ms=2.31,c=SLATE,mew=.36,mec=WHITE,zorder=2)
        interval(a,y+.007,u['mean'],*json.loads(u.interval),GREY,'s',False,3.47,.81)
        interval(a,y+.26,v,*json.loads(ci),BLUE,'o',True,3.5,.91)
    def locate(family,pol):
        def filt(tab):
            u=tab[(tab.family==family)&(tab.metric=='Q')]
            ans=u[u.terms.map(lambda v:json.loads(v)[1][1][-2]==pol)].set_index('case')
            assert ans.index.is_unique and len(ans)==(16 if family=='J2_primary' else 4)
            return ans
        return filt(tw),filt(TEST)
    key(f,[glyph(SLATE,'o','One fit',ms=2.75),glyph(GREY,'s','Mean over fits','-',True),
           glyph(BLUE,'o','Deployed ensemble','-')],83,3.11)
    ys=np.arange(16)+np.repeat([0,.37,.74,1.11],[7,4,4,1])
    for j,(title,pol,lim,ticks) in enumerate((
            ('a   Feedback network',None,(7.7,30.12),[10,15,20,25,30]),
            ('b   Minus feedback tree',TREE,(-1.24,2.98),[-1,0,1,2]),
            ('c   Minus fixed price',POOL,(-2.71,8.64),[-2,0,2,4,6,8]))):
        x=19.64+49.61*j
        a=axis(f,x,14.72,43.54,80.47)
        head(f,x,10.02,title)
        rowaxis(a,ys,TAGS if not j else None,j>0,(7,11,15))
        if j:u,v=locate('J2_primary',pol)
        for y,tag in zip(ys,TAGS):
            if j:estimates(a,y,u.loc[tag],v.loc[tag,'delta'],v.loc[tag,'percentile95'])
            else:estimates(a,y,ind.loc[tag],bench.loc[tag,'Q_per480'],bench.loc[tag,'Q_ci'])
        a.set(xlim=lim,xticks=ticks,xlabel='Q per 480 s' if not j else 'ΔQ per 480 s')
    head(f,.63,110.62,'d   Full recipe minus each alternative, ΔQ per 480 s')
    labels=['busy8','busy64','slow','ref11']
    recipes=['no_switch','old_sampler','no_anchor','no_curriculum','price_blind']
    for j,(rec,title) in enumerate(zip(recipes,['No redraw','Mixture','No anchor','No ramp','Hidden fees'])):
        x=17.49+30*j
        a=axis(f,x,121.72,25.51,22.46)
        rowaxis(a,np.arange(4),labels if not j else None,j<4,(1,2,3))
        u,v=locate('J2a_recipe',rec)
        for k,tag in enumerate(labels):estimates(a,k,u.loc[tag],v.loc[tag,'delta'],v.loc[tag,'percentile95'])
        note(f,x+12.75,117.19,title,bold=True,align='center')
        if j==4:a.set(xlim=(19.2,28.7),xticks=[20,24,28])
        else:a.set(xlim=(-1.13,2.99),xticks=[-1,0,1,2])
    save(f,'S6')

def S7():
    f=canvas(173.5,True)
    df=pd.read_csv(T/'price_bands.csv.gz')
    key(f,[glyph(BLUE,None,'Feedback network','-'),glyph(ORANGE,None,'Feedback tree','--'),
           Patch(fc='#E8EDF2',label='Disturbance')],82.8,3.23)
    def panel(x,y,width,tag,split,idx):
        tags={'burst':[(160,320)],'slow':[(240,480)],'ref00':[],'ref11':[(160,320)],
              'campaign':[(640,800),(1120,1280)]}
        caps={'burst':[.04,.02],'slow':[.1,.01,4],'ref00':[.05,.03],
              'ref11':[.05,.03],'campaign':[.05,.03]}
        limits=caps[tag]
        title=tag+'   '+split
        head(f,x-.79,y-4.21,chr(97+idx)+'   '+title)
        horizon=1440 if tag=='campaign' else 480
        xx=np.arange(0,horizon+20,20)
        for j,c in enumerate(limits):
            a=axis(f,x,y+j*13.47,width,10.75)
            for start,end in tags[tag]:
                a.axvspan(start,end,fc='#E8EDF2')
            if horizon==1440:
                for v in (480,960):counter(a,True,value=v)
            for k,pol in enumerate((NET,TREE)):
                pk=CL.loc[(CL.policy==pol)&(CL.tag==tag)&(CL.split==split),'physical_key'].item()
                z=df[(df.physical_key==pk)&(df.station==j)].sort_values('start')
                assert np.array_equal(z.start,xx[:-1])
                def val(col):
                    w=z[col].to_numpy()
                    return np.r_[w,w[-1]]*(1e6 if j==2 else 1.)
                lo,mean,hi=map(val,['pointwise_lo','mean','pointwise_hi'])
                assert hi.max()<=c+1e-8 and lo.min()>=-1e-10
                color=[BLUE,ORANGE][k]
                a.fill_between(xx,lo,hi,step='post',fc=color,alpha=.17,lw=0)
                a.step(xx,mean,where='post',color=color,lw=.91,ls=['-','--'][k])
            ticklist=np.arange(0,horizon+1,160)
            if tag=='slow':ticklist=[0,120,240,360,480]
            a.set(xlim=(0,horizon),ylim=(-.046*c,1.035*c),xticks=ticklist,
                  yticks=[0,c],yticklabels=['0',(f'{c:g}').lstrip('0')])
            a.tick_params(length=1.7,pad=1.39)
            if j!=len(limits)-1:a.tick_params(labelbottom=False,length=0,axis='x')
            a.set_ylabel('ITW'[j],labelpad=.2,rotation=0,ha='right',va='center',weight='bold')
    for i,label in enumerate(('burst','slow')):
        for j,sp in enumerate('OHF'):
            panel(12.33+j*54.35,[14.74,54.06][i],41.15,label,sp,3*i+j)
    panel(12.33,105.14,41.15,'ref00','F',6)
    panel(66.68,105.14,41.15,'ref11','F',7)
    panel(12.33,142.45,149.84,'campaign','F',8)
    for j,t in enumerate(('I    Inspection','T   Transfer','W  Welding (millionths)')):
        note(f,118.61,109.31+6.7*j,t,size=8.5,col=GREY)
    note(f,141.6,129.32,'Time in seconds',align='center',size=8.5,col=GREY)
    save(f,'S7')

def S8():
    f=canvas(133,True)
    d=pd.read_csv(B/'e6_causal_paired.csv')
    batches=['original','holdout','fresh']
    regs=['sensor16','sensor32','spread16','spread32']
    pols=['Pure-Zero-Price MASC','MASC-Cell','SP-MASC (PD-Online)']
    colors=[SLATE,ORANGE,BLUE];marks='soD'
    h=[glyph(c,m,t,'-') for c,m,t in zip(colors,marks,'OHF')]
    key(f,h+[glyph(INK,'o','Unresolved',open_=True)],87,3.91)
    ys=1.05*np.arange(12)+np.repeat([0,.34,.68,1.02],3)
    labs=[tag+'   '+name for tag in regs for name in ['Zero price','MASC-Cell','Feedback']]
    for i,(kind,title) in enumerate(zip(('isolated','shared','interaction'),
                                        ('a   Private resources','b   Shared resources','c   Interaction'))):
        x=35.43+44.29*i
        a=axis(f,x,15.64,40.58,104.9)
        head(f,x-.29,10.72,title)
        rowaxis(a,ys,labs if not i else None,True,(3,6,9))
        sub=d[d.estimand==kind]
        assert len(sub)==36 and not sub.duplicated(['batch','regime','policy']).any()
        for r in sub.itertuples():
            j=regs.index(r.regime)*3+pols.index(r.policy)
            k=batches.index(r.batch)
            interval(a,ys[j]+(k-1)*.298,r.delta,r.ci_low,r.ci_high,colors[k],marks[k],r.p_holm<.05,3.62,.94)
        a.set(xlim=(-2.59,7.57),xticks=[-2,0,2,4,6])
    note(f,97.74,130.14,'Change in conforming modules per 480 s',align='center')
    save(f,'S8')

def S9():
    f=canvas(175,True)
    df=pd.read_csv(T/'pareto_cloud.csv').query('split=="F"')
    handles=[glyph(GREY,'x','Dominated'),glyph(GREEN,'s','Nondominated',open_=True),
             glyph(INK,'o','Validation choice',open_=True,ms=6.55),
             glyph(BLUE,'D','Feedback'),Patch(fc=PALE,ec=SLATE,hatch='///',lw=.36,label='No welds')]
    key(f,handles,83,3.55,columnspacing=1.08)
    for j,tag in enumerate(('busy16','busy64','overload16','ref11')):
        for k,engine in enumerate(('LG-PPO','MASC')):
            x=12.08+k*82.01;y=15.01+j*40.22
            title=chr(97+2*j+k)+'   '+tag+'    '+('Network','Tree')[k]
            head(f,x,y-4.27,title)
            a=axis(f,x,y,68.42,22.8)
            s=df.loc[df.engine.eq(engine)&df.tag.eq(tag)]
            grid=s[s.grid.ne('PD')]
            ok=grid[grid.L_total.gt(0)]
            nd=ok.loc[ok.nondominated_within_grid.eq(True)]
            dom=ok.loc[ok.nondominated_within_grid.eq(False)]
            n=[len(grid)-len(ok),len(dom),len(nd)]
            assert sum(n)==120 and n[0]==[72,82][k]
            a.grid(axis='y')
            a.scatter(dom.Q,100*dom.Y,marker='x',s=14,color=GREY,lw=.74,zorder=3)
            a.scatter(nd.Q,100*nd.Y,marker='s',s=12.1,facecolors='none',edgecolors=GREEN,lw=.74,zorder=4)
            chosen=grid[grid.selected_on_V4V]
            a.scatter(chosen.Q,100*chosen.Y,marker='o',s=59,facecolors='none',edgecolors=INK,lw=1.04,zorder=6)
            fb=s[s.grid.eq('PD')]
            a.scatter(fb.Q,100*fb.Y,marker='D',s=20,facecolors=BLUE,edgecolors=WHITE,lw=.53,zorder=5)
            counter(a,value=85)
            if j==0 and k==0:
                dup=ok.loc[ok.duplicated(['Q','Y'])]
                assert len(dup)==1
                a.annotate('×2',(dup.Q.item(),100*dup.Y.item()),xytext=(25.0,86.05),fontsize=8.3,
                           arrowprops=dict(arrowstyle='-',color=GREY,lw=.69,shrinkB=3.4))
            lo,hi,ticks=[(17.8,28.7,[18,20,22,24,26,28]),(4.59,29.5,[5,10,15,20,25]),
                         (18.51,30.54,[20,22,24,26,28,30]),(7,23.59,[8,12,16,20,22])][j]
            yl,yh,yt=[(83.68,95.5,[85,90,95]),(83.44,100,[85,90,95,100]),
                      (83.68,95.5,[85,90,95]),(70.5,86.5,[72,76,80,85])][j]
            assert s.Q[s.L_total>0].between(lo,hi).all() and (s.Y.dropna()*100).between(yl,yh).all()
            a.set(xlim=(lo,hi),xticks=ticks,ylim=(yl,yh),yticks=yt)
            if k==0:a.set_ylabel('Yield (%)',labelpad=1.45)
            b=axis(f,x,y+28.67,68.42,2.88)
            for z,v in enumerate(n):
                b.barh(0,v,left=sum(n[:z]),height=1,color=(PALE,LIGHT,GREEN)[z],hatch='///' if z==0 else None,
                       edgecolor=SLATE if z==0 else WHITE,lw=.38)
            b.set(xlim=(0,120),ylim=(-.5,.5))
            b.axis('off')
    note(f,83,171.9,'Conforming modules per 480 s',align='center')
    save(f,'S9')

def S10():
    f=canvas(124,True)
    d=pd.read_csv(T/'latency.csv')
    labels=['Tree, warm','Tree, cleared']+[n+' × '+str(m) for m in (1,5) for n in ('CPU','4090','2080 Ti')]
    ys=np.arange(8)+np.repeat([0,.39,.78],[2,3,3])
    key(f,[glyph(BLUE,'o','Median',open_=True),glyph(INK,'|','p95',ms=6.32),
           glyph(ORANGE,'D','Pooled p99'),glyph(GREY,'x','Maximum'),glyph(GREY,'o','Process p99',ms=3.1)],83,3.34)
    for j,mode in enumerate(('static','pd')):
        y=15.19+j*55.48
        heading=['a   Fixed prices','b   Feedback prices'][j]
        head(f,.56,y-4.45,heading)
        a=axis(f,23.21,y,78.63,41.35)
        b=axis(f,110.95,y,52.36,41.35)
        for z in [a,b]:
            rowaxis(z,ys,labels if z is a else None,False,(2,5))
        v=d.query('pricing==@mode').iloc[[0,1,2,4,6,3,5,7]]
        for y0,r in zip(ys,v.itertuples()):
            folder=ROOT/'data/latency'/f'{r.engine}_{r.pricing}_{r.backend}_{r.models}_{r.native_cold_cache}'
            procs=[]
            for file in sorted(folder.glob('*.npz')):
                with np.load(file,allow_pickle=False) as z:
                    procs.append(z['total_ns']/1e6)
            assert np.shape(procs)==(5,10000)
            p50,p95,p99=np.quantile(procs,[.5,.95,.99])
            assert np.allclose([p50,p95,p99],np.array([r.median_us,r.p95_us,r.p99_us])/1000,rtol=0,atol=1e-8)
            proc99=np.quantile(procs,.99,axis=1)
            assert np.allclose(proc99,np.array(json.loads(r.per_process_quantiles_us))[:,2]/1000,rtol=0,atol=1e-8)
            mx=np.max(procs)
            a.hlines(y0,p50,p99,lw=2.1,color='#A7BBC9')
            a.hlines(y0,p99,mx,lw=.68,color=SLATE,ls='--')
            for value,marker,c,ms in ((p50,'o',BLUE,4.36),(p95,'|',INK,6.73),(p99,'D',ORANGE,3.86),(mx,'x',GREY,4.3)):
                a.plot(value,y0,marker=marker,c=c,mfc=WHITE if marker=='o' else c,ms=ms,ls='none')
            b.plot(proc99,y0+np.linspace(-.22,.22,5),'o',c=GREY,ms=3.02,mec=WHITE,mew=.36)
            b.plot(p99,y0,'D',c=ORANGE,ms=3.72,mec=WHITE,mew=.33)
        a.set_xscale('log')
        a.set(xlim=(.32,65),xticks=[.4,1,2,5,10,20,50],xticklabels=['0.4','1','2','5','10','20','50'])
        a.minorticks_off()
        b.set(xlim=(0,22.5),xticks=[0,5,10,15,20])
        if j:
            a.set_xlabel('Decision call (ms, log scale)')
            b.set_xlabel('Process p99 (ms)')
    save(f,'S10')

if __name__=='__main__':
    draw({func.__name__:func for func in (S1,S2,S3,S4,S5,S6,S7,S8,S9,S10)})
