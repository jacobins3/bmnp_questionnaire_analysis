"""Reanalysis of the BMNP Ethiopian wolf survey data for the revised manuscript.
Place expert_ahp_survey.csv and community_survey.csv in the same folder and run:
    python reanalysis_BMNP.py
Part 1: AHP (primary bipolar scale reading, geometric-mean aggregation, individual CRs,
        alternative scale readings, consistent-expert subset, leave-one-out, global weights).
Part 2: community gender x encounter test and exploratory Firth logistic regression.
Requires numpy, pandas, scipy."""
import numpy as np, pandas as pd
from scipy import stats
def firth_logit(X, y, iters=100, tol=1e-8):
    """Firth penalised logistic regression (handles rare events/separation)."""
    X = np.asarray(X, float); y = np.asarray(y, float); b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p)
        XtWX = X.T @ (X * W[:, None]); inv = np.linalg.inv(XtWX)
        h = np.einsum('ij,jk,ik->i', X * np.sqrt(W)[:, None], inv, X * np.sqrt(W)[:, None])
        step = inv @ (X.T @ (y - p + h * (0.5 - p)))
        b = b + step
        if np.max(np.abs(step)) < tol: break
    se = np.sqrt(np.diag(inv))
    return b, se


# ---------------- PART 1: AHP
import pandas as pd, numpy as np
d=pd.read_csv('expert_ahp_survey.csv')
V=d.iloc[:,30:50].values.astype(float)
RI={3:0.58,4:0.90}
# pairs (i,j) in listing order
pairs={'main':(3,[(0,1),(0,2),(1,2)],range(0,3)),
'C1':(4,[(0,1),(0,2),(0,3),(1,2),(2,3)],range(3,8)),
'C2':(4,[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)],range(8,14)),
'C3':(4,[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)],range(14,20))}
def mp(v,how):
    if how=='direct': return v
    if how=='bipolar': return (v-4) if v>=5 else 1/(6-v)
    if how=='bipolar9': return (2*v-9) if v>=5 else 1/(2*(5-v)+1)  # 5->1,6->3,...9->9
def imp(A):
    n=len(A)
    for i in range(n):
        for j in range(i+1,n):
            if np.isnan(A[i,j]):
                est=[A[i,k]*A[k,j] for k in range(n) if k not in(i,j) and not np.isnan(A[i,k]) and not np.isnan(A[k,j])]
                A[i,j]=np.exp(np.mean(np.log(est))); A[j,i]=1/A[i,j]
    return A
def mats(m,how):
    n,pr,cols=pairs[m]; out=[]
    for r in range(len(V)):
        A=np.full((n,n),np.nan); np.fill_diagonal(A,1)
        for (i,j),c in zip(pr,cols):
            a=mp(V[r,c],how); A[i,j]=a; A[j,i]=1/a
        out.append(imp(A))
    return out
def gw(A): g=np.exp(np.log(A).mean(1)); return g/g.sum()
def ev(A):
    w,v=np.linalg.eig(A); k=np.argmax(w.real); x=np.abs(v[:,k].real); return x/x.sum(), w.real.max()
def cr(A,w=None):
    n=len(A); w=gw(A) if w is None else w; lam=np.mean(A@w/w); return ((lam-n)/(n-1))/RI[n]

import json
names={'main':['C1 Habitat conservation','C2 Community–wildlife coexistence','C3 Sustainable coexistence'],
'C1':['Habitat restoration & protection','Sustainable land-use practices','Community-based conservation','Law enforcement & anti-poaching'],
'C2':['Community education & awareness','Livelihood diversification','Compensation schemes','Participatory management'],
'C3':['Community involvement & participation','Sustainable resource management','Effective governance & law enforcement','Benefit-sharing mechanisms']}
def llsm(m,how,rows=None):
    # log least squares on available comparisons (no imputation), group = all expert judgements
    n,pr,cols=pairs[m]; rows=range(len(V)) if rows is None else rows
    X=[];y=[]
    for r in rows:
        for (i,j),c in zip(pr,cols):
            x=np.zeros(n); x[i]=1; x[j]=-1; X.append(x); y.append(np.log(mp(V[r,c],how)))
    X=np.array(X); X=np.vstack([X,np.ones(n)]); y=np.append(y,0)
    b=np.linalg.lstsq(X,y,rcond=None)[0]; w=np.exp(b); return w/w.sum()
R={}
how='bipolar'
for m in pairs:
    M=mats(m,how); G=np.exp(np.mean(np.log(M),0)); w=gw(G)
    ind=np.array([cr(A) for A in M])
    keep=[A for A,c in zip(M,ind) if c<=0.10]
    w_cons=gw(np.exp(np.mean(np.log(keep),0))) if keep else None
    w_nostr=gw(np.exp(np.mean(np.log([A for k,A in enumerate(M) if k!=1]),0)))
    loo=np.array([gw(np.exp(np.mean(np.log([A for k,A in enumerate(M) if k!=e]),0))) for e in range(len(M))])
    alt={h:gw(np.exp(np.mean(np.log(mats(m,h)),0))) for h in ['direct','bipolar9']}
    altcr={h:cr(np.exp(np.mean(np.log(mats(m,h)),0))) for h in ['direct','bipolar9']}
    R[m]=dict(w=w,G=G,cr=cr(G),ind=ind,ncr=int((ind>0.10).sum()),nkeep=len(keep),w_cons=w_cons,w_nostr=w_nostr,loo_min=loo.min(0),loo_max=loo.max(0),alt=alt,altcr=altcr,llsm=llsm(m,how) if m=='C1' else None)
    print(m,'w',np.round(w,3),'CR',round(cr(G),3),'ind>0.1',R[m]['ncr'],'median ind CR',np.round(np.median(ind),3))
    print('   cons(n=%d)'%len(keep),None if w_cons is None else np.round(w_cons,3),'nostraight',np.round(w_nostr,3))
    print('   loo',np.round(loo.min(0),3),np.round(loo.max(0),3))
    print('   alt',{h:np.round(v,3) for h,v in alt.items()},{h:round(v,3) for h,v in altcr.items()})
    if m=='C1': print('   llsm',np.round(R[m]['llsm'],3))
    print('   G\n',np.round(G,3))
# global
mw=R['main']['w']
glob=[]
for k,cname in enumerate(['C1','C2','C3']):
    for s,wl in zip(names[cname],R[cname]['w']): glob.append((cname,s,wl,mw[k]*wl))
glob.sort(key=lambda x:-x[3])
for i,g in enumerate(glob,1): print(i,g[0],g[1],round(g[2],3),round(g[3],3))
# global under alternative scales
for h in ['direct','bipolar9']:
    gg=sorted([(s,R['main']['alt'][h][k]*wl) for k,cn in enumerate(['C1','C2','C3']) for s,wl in zip(names[cn],R[cn]['alt'][h])],key=lambda x:-x[1])
    print(h,[(s,round(v,3)) for s,v in gg[:4]])

# ---------------- PART 2: community
import pandas as pd, numpy as np
from scipy import stats
d=pd.read_csv('community_survey.csv'); c=d.columns
X=pd.DataFrame({'male':(d[c[2]]=='Male').astype(float),'age10':d[c[3]]/10,'log_cattle':np.log1p(d[c[16]]),'log_smallstock':np.log1p(d[c[17]]+d[c[18]]),'hh':d[c[6]]})
X.insert(0,'const',1.0)
for nm,y in [('encounter',(d[c[20]]=='Yes').astype(float))]:
    b,se=firth_logit(X.values,y.values)
    print(nm,pd.DataFrame({'OR':np.exp(b),'lo':np.exp(b-1.96*se),'hi':np.exp(b+1.96*se),'p':2*stats.norm.sf(abs(b/se))},index=X.columns).round(3))
# predation (any 'Yes') vs small stock ownership
y=(d[c[24]]=='Yes')
ss=(d[c[17]]+d[c[18]])>0
print(pd.crosstab(ss,y)); print(stats.fisher_exact(pd.crosstab(ss,y).values))
print('yes among smallstock holders',y[ss].sum(),ss.sum())
