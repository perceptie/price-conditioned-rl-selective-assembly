"""Rebuild F1, F2 and F4–F8 from the public tables and Blender renders."""
from jims_style import *
import sys

def F1():
    f=canvas(91)
    for name,rect in [('cell',[.00,.365,.535,.548]),('Held',[.025,.079,.21,.256]),('Installed',[.275,.079,.21,.256])]:
        a=f.add_axes(rect)
        a.imshow(plt.imread(ROOT/'figures/renders'/(name+'.png')))
        a.axis('off')
    f.text(.01,.938,'a   Shared assembly cell',weight='bold',fontsize=9.5)
    for x,y,name in [(.135,.847,'Inspect'),(.268,.847,'Transfer'),(.433,.883,'Weld'),(.269,.374,'Waiting pallet')]:
        f.text(x,y,name,ha='center',fontsize=8.5)
    for x,y,u,v in [(.135,.832,.134,.775),(.268,.832,.249,.736),(.433,.871,.366,.815),(.252,.414,.219,.548)]:
        f.add_artist(Line2D([x,u],[y,v],color=GREY,lw=.7,transform=f.transFigure))
    f.text(.13,.048,'Held for inspection',ha='center',color=ORANGE,weight='bold')
    f.text(.385,.048,'Installed in slot 3',ha='center',color=BLUE,weight='bold')
    for k,(metric,unit,y) in enumerate([('Q','b   Conforming modules per 480 s',.58),('Y','c   Shipped yield (%)',.155)]):
        a=f.add_axes([.633,y,.34,.265])
        title(a,unit)
        a.grid(axis='y')
        for i,pol in enumerate([NET,'LG-PPO-EqBudget']):
            d=F[(F.policy==pol)&F.tag.str.startswith('busy')].sort_values('read_budget')
            x=d.read_budget.values
            m=d['Q_per480' if not k else 'Y'].values*(100 if k else 1)
            ci=np.array(d[metric+'_ci'].map(json.loads).tolist())*(100 if k else 1)
            a.errorbar(x,m,yerr=[m-ci[:,0],ci[:,1]-m],capsize=2,elinewidth=.95,color=[BLUE,ORANGE][i],
                       marker=['o','s'][i],ls=['-','--'][i],mfc=['white',ORANGE][i])
        a.set(xticks=[8,16,32,64],xlim=(4,68),ylim=(6,30) if not k else (84,102))
        if k:a.set_xlabel('Read allowance per order')
    key(f,[dot(BLUE,'o','Feedback','-',True),dot(ORANGE,'s','Unpriced','--')],x=.79)
    save(f,'F1')

def F2():
    f=canvas(58)
    df=pd.read_csv(B/'budget_norm.csv')
    axs=f.subplots(1,3)
    f.subplots_adjust(left=.065,right=.984,bottom=.215,top=.72,wspace=.31)
    for a,metric,t in zip(axs,['D','reads','busy_D'],['a   Pr(release and conform)','b   Reads per order','c   Fluid output per 480 s']):
        title(a,t)
        a.grid(axis='y')
        for i,obj in enumerate(['D','J']):
            d=df[df.obj==obj].sort_values('B')
            line(a,d.B,d[metric],i)
        a.set(xticks=[4,12,20,32,40],xlabel='Read allowance')
    key(f,[dot(BLUE,'o','Maximize conforming delivery','-'),dot(ORANGE,'s','Maximize release','--',True)])
    save(f,'F2')

def F4():
    f=canvas(109)
    ys=np.arange(16)+np.repeat([0,.45,.9,1.35],[7,4,4,1])
    rows=TEST[TEST.family=='J2_primary']
    for i,(x,pol) in enumerate(zip([.155,.362,.59,.797],[TREE,TREE,POOL,POOL])):
        a=f.add_axes([x,.106,.177,.724])
        forest(a,ys,TAGS if i==0 else None)
        metric=['Q','Y'][i%2]
        d=rows[(rows.metric==metric)&(rows.terms.map(lambda v:json.loads(v)[1][1][3])==pol)].set_index('case').loc[TAGS]
        for y,row in zip(ys,d.itertuples()):
            interval(a,y,row.delta,*json.loads(row.percentile95),[BLUE,PURPLE][i//2],['o','s'][i//2],row.p_holm<.05)
        for j in [7,11,15]:a.axhline((ys[j-1]+ys[j])/2,c=LIGHT,lw=.8)
        a.set(xlim=(-2.2,2.6) if not i%2 else (-7.2,2.2),xticks=[-2,0,2] if not i%2 else [-6,-3,0,2])
        a.set_title('ΔQ (modules)' if not i%2 else 'ΔY (pp)',loc='center')
    for x,t in [(.346,'a   Feedback network − feedback tree'),(.782,'b   Feedback network − pooled network')]:
        f.text(x,.94,t,ha='center',weight='bold',fontsize=9.2)
    key(f,[dot(INK,'o','Holm p < 0.05'),dot(INK,'o','Unresolved',open_=True)],y=.06)
    save(f,'F4')

def F5():
    f=canvas(76)
    a=f.add_axes([.09,.175,.32,.65])
    title(a,'a   Same order state')
    a.axvspan(1,2.06,color='#EEF2F4')
    for i,p in enumerate(['LG-PPO','MASC']):
        x,y=price_sweep(p,[1,1,1])
        line(a,x,y,i,['Network','Tree'][i])
    a.legend(loc='center right',bbox_to_anchor=(1,.32))
    a.set(xlim=(-.06,2.06),ylim=(-4,106),xticks=[0,.5,1,1.5,2],xlabel='Price scale (× cube corner)',ylabel='Actions changed (%)')
    a=f.add_axes([.555,.175,.41,.65])
    title(a,'b   Price inputs during production')
    tags=['busy8','busy64','slow','ref11']
    forest(a,range(4),tags)
    rows=TEST.query('family=="J2a_cross" and metric=="Q"')
    for r in rows.itertuples():
        t=json.loads(r.terms)
        i=2 if len(t)==4 else int(t[0][1][-1])
        interval(a,tags.index(r.case)+.23*(i-1),r.delta,*json.loads(r.percentile95),[BLUE,ORANGE,GREEN][i],['o','s','^'][i],r.p_holm<.05)
    a.set(xlabel='ΔQ (modules per 480 s)',xlim=(-2.33,.83))
    key(f,[dot(BLUE,'o','Action only'),dot(ORANGE,'s','Priority only'),dot(GREEN,'^','Interaction')],x=.69)
    save(f,'F5')

def F6():
    f=canvas(63)
    df=pd.read_csv(T/'campaign_accounting.csv')
    axes=f.subplots(1,3)
    f.subplots_adjust(left=.057,right=.988,wspace=.27,top=.737,bottom=.18)
    for a,col,t in zip(axes,['conforming','terminated','mean_wip'],['a   Conforming modules','b   Orders terminated','c   Waiting + active orders']):
        d=df[(df.metric==col)&(df.window!='all')]
        title(a,t)
        for i,c in enumerate([BLUE,ORANGE]):
            a.bar(np.arange(3)+.18*(2*i-1),d[['feedback','pooled'][i]],.34,color=c,hatch='///' if i else None,edgecolor='white',lw=.35)
        a.set_xticks(range(3),['First','Second','Third'])
        a.set_xlabel('480 s window')
        a.grid(axis='y')
    key(f,[Patch(fc=BLUE,label='Feedback'),Patch(fc=ORANGE,ec='white',hatch='///',label='Pooled price')])
    save(f,'F6')

def F7():
    f=canvas(78)
    a=f.add_axes([.091,.18,.305,.602])
    title(a,'a   Yield with reference checks')
    tags=['ref00','ref10','ref01','ref11']
    a.axvline(85,c=GREY,ls='--',lw=.95)
    for i,df in enumerate([F,pd.read_csv(T/'calibration.csv').query('reference_calibration==False')]):
        for r in df[(df.policy==NET)&df.tag.isin(tags)].itertuples():
            interval(a,tags.index(r.tag)+(.12 if i else -.12),100*r.Y,*[100*v for v in json.loads(r.Y_ci)],BLUE if not i else ORANGE,'o' if not i else 's',not i)
    a.set(yticks=range(4),yticklabels=tags,ylim=(3.42,-.55),xlim=(70,87),xlabel='Pooled yield (%)')
    key(f,[dot(BLUE,'o','Corrected'),dot(ORANGE,'s','Ignored',open_=True)],x=.211)
    a=f.add_axes([.59,.18,.393,.602])
    title(a,'b   Static prices by outcome')
    d=pd.read_csv(T/'pareto_cloud.csv').query('split=="F" and grid!="PD"')
    names=[]
    for j,tag in enumerate(['busy16','busy64','overload16','ref11']):
        for i,eng in enumerate(['LG-PPO','MASC']):
            r=d[(d.engine==eng)&(d.tag==tag)]
            n=[(r.L_total==0).sum(),((r.L_total>0)&(r.Y<.85)).sum(),((r.L_total>0)&(r.Y>=.85)).sum()]
            assert sum(n)==120
            y=2.45*j+i
            names.append((y,tag+'  '+['Net','Tree'][i]))
            for k,num in enumerate(n):
                left=sum(n[:k])
                a.barh(y,num,left=left,color=[LIGHT,ORANGE,BLUE][k],height=.81)
                if num>=8:a.text(left+.5*num,y,str(num),va='center',ha='center',color='white' if k else INK)
    a.set(yticks=[p[0] for p in names],yticklabels=[p[1] for p in names],xlim=(0,120),ylim=(8.97,-.65),xticks=[0,30,60,90,120],xlabel='Price vectors')
    a.tick_params(axis='y',length=0)
    key(f,[Patch(fc=LIGHT,label='No welds'),Patch(fc=ORANGE,label='Below 85%'),Patch(fc=BLUE,label='At least 85%')],x=.72)
    save(f,'F7')

def F8():
    f=canvas(103)
    rows=TEST.query('family=="J3_capacity" and metric=="Q"')
    mat=np.full((2,12,4),np.nan)
    stars=np.zeros_like(mat,dtype=bool)
    for r in rows.itertuples():
        t=json.loads(r.terms)
        _,gap,p,c,pol=t[0][1]
        i,j,k=['12','8'].index(gap),POL.index(pol),{('3','111'):0,('4','111'):1,('3','211'):2,('3','121'):3}[p,c]
        mat[i,j,k]=r.delta
        stars[i,j,k]=r.p_holm<.05
    assert np.isfinite(mat).all() and stars.sum()==89
    cmap=mpl.colors.LinearSegmentedColormap.from_list('signed',[ORANGE,'#FCFAF6',BLUE])
    for i,x in enumerate([.214,.611]):
        a=f.add_axes([x,.172,.365,.65])
        im=a.imshow(mat[i],vmin=-10,vmax=10,cmap=cmap,aspect='auto')
        a.set(xticks=range(4),xticklabels=['2 → 3','3 → 4','+ probe','+ robot'],yticks=range(12),yticklabels=POL if not i else [])
        a.xaxis.tick_top()
        a.tick_params(length=0)
        for spine in a.spines.values():spine.set_visible(False)
        for j,k in np.ndindex((12,4)):
            v=mat[i,j,k]
            a.text(k,j,f'{round(v,3):+.3f}'.replace('-','−')+('*' if stars[i,j,k] else ''),ha='center',va='center',color='white' if np.dot(np.power((np.array(im.to_rgba(v)[:3])+.055)/1.055,2.4),[.2126,.7152,.0722])<.22 else INK,fontsize=8.45)
        for y in [2.5,5.5,8.5]:a.axhline(y,c='white',lw=1.5)
        a.axvline(1.5,c='white',lw=2)
        f.text(x+.182,.932,['a   12 s between arrivals','b   8 s between arrivals'][i],ha='center',weight='bold',fontsize=9.5)
        for dx,t in [(.09,'Pallets'),(.275,'Stations')]:f.text(x+dx,.886,t,ha='center',color=GREY)
    bar=f.colorbar(im,cax=f.add_axes([.327,.102,.54,.022]),orientation='horizontal',ticks=[-10,-5,0,5,10])
    bar.set_label('Change in conforming modules per 480 s',labelpad=1)
    save(f,'F8')

if __name__=='__main__':
    for fun in [F1,F2,F4,F5,F6,F7,F8]:
        if len(sys.argv)==1 or fun.__name__ in sys.argv[1:]:
            fun()
