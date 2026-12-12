"""Online Resource. Each figure uses the same fixed output width."""
import sys
from jims_style import *

def S1():
    f=canvas(103,True)
    s=f.add_gridspec(2,4,left=.082,right=.977,bottom=.11,top=.834,wspace=.55,hspace=.72)
    data=pd.read_csv(B/'budget_cell2.csv')
    for j,(col,t) in enumerate(zip(['D','J','reads','busy_D'],['a   Delivery','b   Release','c   Reads/order','d   Output/480 s'])):
        a=f.add_subplot(s[0,j])
        for i,obj in enumerate(['D','J']):
            r=data[data.obj==obj].sort_values('B')
            line(a,r.B,r[col],i)
        a.set(xticks=[4,16,28,40],xlabel='Read allowance')
        title(a,t)
    d=pd.read_csv(B/'j_tail.csv')
    for j,col in enumerate(['failprob','reads']):
        a=f.add_subplot(s[1,j*2:j*2+2])
        a.plot(d.B,np.log10(d[col]) if j==0 else d[col],color=ORANGE)
        if j==0:a.set(yticks=[-30,-20,-10,0])
        a.set(xlabel='Read allowance',xticks=[2,24,48,72,104])
        title(a,['e   Log release failure (base 10)','f   Mean reads per order'][j])
    key(f,[dot(BLUE,'o','Maximize conforming delivery','-'),dot(ORANGE,'s','Maximize release','--',True)])
    save(f,'S1')

def S2():
    f=canvas(142,True)
    d=pd.read_csv(B/'b1.csv').query('omega==0')
    idx=['case','b','beta']
    m=d.pivot(index=idx,columns='B',values='gapD_pp')
    m=m.loc[m.abs().max(axis=1).nlargest(12).index]
    a=f.add_axes([.381,.511,.47,.392])
    lim=np.abs(m.values).max()
    im=a.imshow(m,aspect='auto',vmin=-lim,vmax=lim,cmap=mpl.colors.LinearSegmentedColormap.from_list('gap',[ORANGE,'white',BLUE]))
    a.set(yticks=range(len(m)),yticklabels=[f"{c.replace('_',' ')}   {b:g}   {beta:.2f}" for c,b,beta in m.index],
          xticks=range(5),xticklabels=m.columns,xlabel='Read allowance')
    for i,j in np.ndindex(m.shape):
        a.text(j,i,('0.0' if abs(m.iloc[i,j])<.05 else f'{m.iloc[i,j]:+.1f}'.replace('-','−')),ha='center',va='center',color='white' if np.dot(np.power((np.array(im.to_rgba(m.iloc[i,j])[:3])+.055)/1.055,2.4),[.2126,.7152,.0722])<.22 else INK)
    title(a,'a   Order 12 minus order 21 (pp)')
    f.text(.347,.918,'Case, b and β',ha='right',weight='bold')
    f.colorbar(im,cax=f.add_axes([.89,.511,.018,.392]))
    for i,name in enumerate(['sensor_b0.8_G101','spread_G71']):
        a=f.add_axes([.106+.485*i,.092,.37,.246])
        v=json.loads((B/('b2_'+name+'.json')).read_text())
        st,dy=[np.max(list(v[k].values()),axis=0) for k in ['static','dynamic']]
        gain=100*(dy-st)
        a.vlines(np.arange(len(dy)),0,gain,color=BLUE)
        a.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5,integer=True))
        a.plot(gain,'o',ms=3,c=BLUE)
        title(a,['b   Sensor noise varies','c   Prior spread varies'][i])
        a.set(xlabel='Read allowance',ylabel='Adaptive gain (pp)',ylim=(-.0004,.0105),yticks=[0,.005,.01])
    save(f,'S2')

def S3():
    f=canvas(67,True)
    d=pd.read_csv(B/'e3b_lot_drift_counts.csv').groupby(['mode','mu']).sum(numeric_only=True)
    axes=f.subplots(1,2)
    f.subplots_adjust(left=.076,right=.97,wspace=.25,top=.743,bottom=.197)
    for j,a in enumerate(axes):
        title(a,['a   Conforming deliveries per 100 orders','b   Shipped yield (%)'][j])
        if j:a.axhline(85,c=GREY,ls=':',lw=.85)
        h=[]
        for i,mode in enumerate(['anticip','gate','iid','oracle']):
            z=d.loc[mode]
            h.append(line(a,z.index,100*z.qualified/z[['orders','delivered'][j]],i,
                          ['Before installation','Gate only','Nominal','Known lot mean'][i]))
        a.set(xlabel='Lot mean / prior standard deviation',xticks=[0,.25,.5,.75])
    key(f,h)
    save(f,'S3')

def S4():
    f=canvas(146,True)
    s=f.add_gridspec(3,12,left=.075,right=.979,bottom=.093,top=.864,wspace=3.7,hspace=.72)
    colors=[BLUE,ORANGE,GREEN,PURPLE,GREY]
    for j,(rec,label) in enumerate(zip(['full','no_switch','old_sampler','no_anchor','no_curriculum','price_blind','lg','a2c'],
                                      ['Full','Fixed in order','Biased sampler','No teacher','No ramp','Hidden prices','Unpriced PPO','A2C'])):
        a=f.add_subplot(s[j//4,(j%4)*3:(j%4+1)*3])
        for k,sd in enumerate(SEEDS):
            df=pd.read_csv(ROOT/f'models/training_curves/{rec}_{sd}.csv.gz')
            z=df.groupby((df['update']-1)//300)[['qualified','ended']].sum()
            assert len(z)==6
            a.plot(np.arange(1,7)*300,z.qualified/z.ended,c=colors[k],lw=.9,marker='os^Dx'[k],ms=3)
        a.set(xticks=[300,1050,1800],xticklabels=['300','','1800'],ylim=(-.045,1.01),xlabel='Update')
        title(a,chr(97+j)+'   '+label)
        if j%4==0:a.set_ylabel('Fraction')
    bottom=[f.add_subplot(s[2,i*4:i*4+4]) for i in range(3)]
    for k,sd in enumerate(SEEDS):
        w=pd.read_csv(ROOT/f'data/warm/cell_full_{sd}.csv')
        z=w.groupby((w['update']-1)//20)[['environment_steps','qualification']].mean()
        bottom[0].plot(z.environment_steps/1e6,z.qualification,color=colors[k],lw=.85,marker='os^Dx'[k],ms=2.8)
        with gzip.open(ROOT/f'models/training_curves/collector_{sd}.json.gz','rt') as fp:
            df=pd.DataFrame(json.load(fp)['history'])
        for a,col in zip(bottom[1:],['lambda_I','lambda_T']):
            a.plot(df.optimized_decisions.cumsum()/1e6,df[col],color=colors[k],lw=.85,marker='os^Dx'[k],ms=2.5,markevery=15)
    for j,a in enumerate(bottom):
        if j:a.set(ylim=(-.004,.054),yticks=[0,.025,.05],xlim=(0,8.4))
        a.set_xlabel('Steps (millions)' if not j else 'Decisions (millions)')
        title(a,['i   Initial qualification','j   Inspection multiplier','k   Transfer multiplier'][j])
    key(f,[dot(c,m,str(sd),'-') for sd,c,m in zip(SEEDS,colors,'os^Dx')])
    save(f,'S4')

def S5():
    f=canvas(136,True)
    data=json.loads((ROOT/'data/fixed_states/F_summary.json').read_text())
    dirs=['I','T','W','IT','IW','TW','ITW']
    scales=[.25,.5,1,1.5,2]
    s=f.add_gridspec(3,4,left=.088,right=.974,bottom=.147,top=.885,hspace=.56,wspace=.28)
    for j,group in enumerate(['all','root','reread']):
        for k in range(4):
            a=f.add_subplot(s[j,k])
            mat=np.full((7,5),np.nan)
            for r in data:
                if r['policy']!=['LG-PPO_deploy','MASC_deploy'][k//2] or r['group']!=group:continue
                v=r['direction_scale']
                if not v[3]:continue
                i=dirs.index(''.join(t for b,t in zip(v,'ITW') if b))
                mat[i,scales.index(v[3])]=100*r[['changed','aborted'][k%2]]/r['states']
                n=r['states']
            assert np.isfinite(mat).all()
            im=a.imshow(mat,aspect='auto',vmin=0,vmax=100,cmap=mpl.colors.LinearSegmentedColormap.from_list('rate',['#F7FAFC',BLUE]))
            a.axvline(2.5,c=INK,lw=1)
            a.set(yticks=range(7),yticklabels=dirs if k==0 else [],xticks=range(5),xticklabels=['.25','.5','1','1.5','2'])
            a.tick_params(length=0)
            if not k:a.set_ylabel(['All','Unread 1st','Reread'][j]+f' ({n:,})')
            a.set_title(['Changed','Abandoned'][k%2],loc='center')
    for x,name in zip([.292,.772],['a   Network','b   Tree']):f.text(x,.965,name,weight='bold',ha='center')
    f.colorbar(im,cax=f.add_axes([.25,.074,.56,.022]),orientation='horizontal',label='Share of states (%)')
    save(f,'S5')

def S6():
    f=canvas(106,True)
    t=pd.read_csv(T/'two_way_seed_shift.csv').query('family=="J2_primary" and metric=="Q"')
    d=pd.read_csv(T/'individual_fits_two_way_absolute.csv').query('family=="J2" and policy_or_recipe==@NET and metric=="Q"')
    axes=f.subplots(1,3)
    f.subplots_adjust(left=.151,right=.976,top=.827,bottom=.125,wspace=.17)
    for i,a in enumerate(axes):
        forest(a,range(16),TAGS if i==0 else None)
        for j,tag in enumerate(TAGS):
            if not i:
                r=d[d.case==tag].iloc[0]
                v=F[(F.tag==tag)&(F.policy==NET)].Q_per480.iloc[0]
            else:
                pol=[TREE,POOL][i-1]
                r=t[(t.case==tag)&t.terms.str.contains(pol)].iloc[0]
                v=TEST[(TEST.family=='J2_primary')&(TEST.metric=='Q')&(TEST.case==tag)&TEST.terms.str.contains(pol)].delta.iloc[0]
            vals=json.loads(r.per_seed)
            a.scatter(vals,np.full(5,j-.17),color=GREY,s=8,alpha=.68)
            interval(a,j+.13,r['mean'],*json.loads(r.interval),BLUE)
            a.plot(v,j+.13,marker='D',color=ORANGE,ms=4,mfc='white',ls='none')
        title(a,['a   Feedback network','b   Minus tree','c   Minus pooled'][i])
        a.set_xlabel('Modules per 480 s' if i==0 else 'ΔQ per 480 s')
    key(f,[dot(GREY,'o','Individual fits'),dot(BLUE,'o','Mean and two-way interval','-'),dot(ORANGE,'D','Deployed ensemble',open_=True)])
    save(f,'S6')

def S7():
    f=canvas(156,True)
    price=pd.read_csv(T/'price_bands.csv.gz')
    axes=f.subplots(3,3)
    f.subplots_adjust(left=.091,right=.971,top=.876,bottom=.102,wspace=.35,hspace=.51)
    for j,(a,(tag,split)) in enumerate(zip(axes.flat,[(t,v) for t in ['burst','slow'] for v in 'OHF']+[(t,'F') for t in ['ref00','ref11','campaign']])):
        for i,pol in enumerate([NET,TREE]):
            pk=CL[(CL.policy==pol)&(CL.split==split)&(CL.tag==tag)].physical_key.item()
            for k,c in enumerate([BLUE,ORANGE,GREEN]):
                z=price[(price.physical_key==pk)&(price.station==k)].sort_values('start')
                x=np.r_[z.start,z.start.iloc[-1]+20]
                def extend(key):
                    return np.r_[z[key],z[key].iloc[-1]]
                a.fill_between(x,extend('pointwise_lo'),extend('pointwise_hi'),color=c,alpha=.105,step='post',lw=0)
                a.step(x,extend('mean'),where='post',color=c,ls=['-','--'][i],lw=1)
        a.set_ylim(bottom=-.0003)
        a.set_xticks([0,240,480] if j<8 else [0,720,1440])
        title(a,chr(97+j)+'   '+tag+'   '+split)
        if j>=6:a.set_xlabel('Time (s)')
        if j%3==0:a.set_ylabel('Station price')
    key(f,[Line2D([],[],color=c,ls=ls,label=n) for c,ls,n in
           [(BLUE,'-','Inspection'),(ORANGE,'-','Transfer'),(GREEN,'-','Welding'),(INK,'-','Network'),(INK,'--','Tree')]])
    save(f,'S7')

def S8():
    f=canvas(163,True)
    d=pd.read_csv(B/'e6_causal_paired.csv')
    axes=f.subplots(1,3)
    f.subplots_adjust(left=.257,right=.977,top=.877,bottom=.086,wspace=.135)
    regs=['sensor16','sensor32','spread16','spread32']
    pols=['Pure-Zero-Price MASC','MASC-Cell','SP-MASC (PD-Online)']
    labels=[reg+'   '+name for reg in regs for name in ['Zero price','MASC-Cell','Feedback']]
    ys=np.arange(12)+np.repeat(np.arange(4)*.3,3)
    assert len(d)==108
    for i,(a,est) in enumerate(zip(axes,['isolated','shared','interaction'])):
        forest(a,ys,labels if not i else None)
        for r in d[d.estimand==est].itertuples():
            j=regs.index(r.regime)*3+pols.index(r.policy)
            k=['original','holdout','fresh'].index(r.batch)
            interval(a,ys[j]+(k-1)*.254,r.delta,r.ci_low,r.ci_high,[GREY,ORANGE,BLUE][k],'soD'[k],r.p_holm<.05)
        for k in [3,6,9]:a.axhline((ys[k]+ys[k-1])/2,color=LIGHT,lw=.85)
        title(a,['a   Isolated','b   Shared','c   Interaction'][i])
        a.set(xlim=(-2.5,7.6),xticks=[-2,0,2,4,6],xlabel='ΔQ per 480 s')
    key(f,[dot(GREY,'s','O'),dot(ORANGE,'o','H'),dot(BLUE,'D','F'),dot(INK,'o','Holm p < 0.05'),dot(INK,'o','Unresolved',open_=True)])
    save(f,'S8')

def S9():
    f=canvas(105,True)
    d=pd.read_csv(T/'pareto_cloud.csv').query('split=="F"')
    axes=f.subplots(2,4)
    f.subplots_adjust(left=.101,right=.982,top=.818,bottom=.115,wspace=.2,hspace=.39)
    for i,eng in enumerate(['LG-PPO','MASC']):
        for j,tag in enumerate(['busy16','busy64','overload16','ref11']):
            a=axes[i,j]
            s=d[(d.engine==eng)&(d.tag==tag)]
            z=s[(s.grid!='PD')&(s.L_total>0)]
            a.axhline(85,color=GREY,lw=.8,ls='--')
            for nd,c in enumerate(['#9BAEB8',GREEN]):
                v=z[z.nondominated_within_grid==bool(nd)]
                a.scatter(v.Q,v.Y*100,c=c,s=11,alpha=.83,edgecolor='none')
            for v,m,c in [(s[s.selected_on_V4V],'s',ORANGE),(s[s.grid=='PD'],'D',BLUE)]:
                a.scatter(v.Q,v.Y*100,marker=m,edgecolor=c,s=33 if m=='s' else 18,facecolor='none' if m=='s' else BLUE,lw=1.15)
            a.set(xlim=(-1,31.5),ylim=(min(64,d.Y.min()*100-2),102),xticks=[0,10,20,30])
            if j:a.tick_params(labelleft=False)
            else:a.set_ylabel(['Network','Tree'][i]+' yield (%)')
            if i:a.set_xlabel('Q per 480 s')
            title(a,chr(97+i*4+j)+'   '+tag)
    key(f,[dot('#9BAEB8','o','Dominated'),dot(GREEN,'o','Nondominated'),dot(ORANGE,'s','Validation choice',open_=True),dot(BLUE,'D','Feedback')])
    save(f,'S9')

def S10():
    f=canvas(91,True)
    d=pd.read_csv(T/'latency.csv').query('pricing=="pd"').iloc[[0,1,2,4,6,3,5,7]]
    axes=f.subplots(1,2)
    f.subplots_adjust(left=.26,right=.97,bottom=.153,top=.79,wspace=.19)
    labels=['Tree, warm cache','Tree, cold cache']+[str(n)+' × PPO, '+r for n in [1,5] for r in ['CPU','4090','2080 Ti']]
    ys=np.arange(8)+np.repeat([0,.3,.6],[2,3,3])
    for i,a in enumerate(axes):
        a.set(yticks=ys,yticklabels=labels if not i else [],ylim=(8.2,-.55),xlim=(0,17) if not i else (0,None),xlabel='Time (ms)')
        a.grid(axis='x')
        title(a,['a   Pooled quantiles','b   Tail across five processes'][i])
        for y,r in zip(ys,d.itertuples()):
            p99=r.p99_us/1000
            if not i:
                a.hlines(y,r.median_us/1000,p99,color=GREY,lw=.85)
                a.plot(r.median_us/1000,y,'o',mfc='white',c=BLUE)
                a.plot(r.p95_us/1000,y,'|',ms=7,c=INK)
            else:
                v=np.array(json.loads(r.per_process_quantiles_us))[:,2]/1000
                a.scatter(v,y+np.linspace(-.19,.19,5),s=12,c=GREY)
            a.plot(p99,y,'D',ms=4,color=ORANGE)
        if i:a.autoscale(axis='x')
    key(f,[dot(BLUE,'o','Median',open_=True),dot(INK,'|','p95'),dot(ORANGE,'D','Pooled p99'),dot(GREY,'o','Process p99')])
    save(f,'S10')

if __name__=='__main__':
    for fun in [S1,S2,S3,S4,S5,S6,S7,S8,S9,S10]:
        if len(sys.argv)==1 or fun.__name__ in sys.argv[1:]:
            fun()
