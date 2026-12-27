# p7-05: can missed weeds be predicted on another date or field from predicted blob sizes, without labels there?
# PASS RULE (fixed before running): label-free recall estimate has mean absolute error <=0.10 over maps AND >=30% lower than the naive
# estimate (same recall as the source maps), in at least 2 of 3 networks, in BOTH tests (other date/place, other field).
import os,glob,time,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline
t0=time.time(); OUT=os.environ.get('P7_OUT3','/kaggle/working')
PR=os.environ.get('P7_PRED') or os.path.dirname(glob.glob('/kaggle/input/**/plants_pred.csv',recursive=True)[0]); PREP=os.environ.get('P7_PREP') or os.path.dirname(glob.glob('/kaggle/input/**/prep/plants.csv',recursive=True)[0])
A=pd.read_csv(PR+'/plants_pred.csv'); NETS=[c[6:] for c in A.columns if c.startswith('pmiss_')]; MAPS=list(dict.fromkeys(A['map']))
def fixv(m,v):
    if m!='train_test_220601_beets': return v
    w=np.load(PREP+'/train_test_220516_beets.npz')['valid']; o=np.zeros_like(v); h=min(v.shape[0],w.shape[0]); k=min(v.shape[1],w.shape[1]); o[:h,:k]=w[:h,:k]; return v&o
rows=[]
for m in MAPS:
    z=np.load(f'{PREP}/{m}.npz'); g=float(z['g']); val=fixv(m,z['valid']); pid=z['pid']; q=A[A['map']==m].set_index('pid')
    for n in NETS:
        L,k=ndi.label((np.load(f'{PR}/weed_{n}_{m}.npz')['weed']>=127.5)&val); sz=np.bincount(L.ravel(),minlength=k+1)
        ov=(L>0)&(pid>0); key=L[ov].astype(np.int64)*(pid.max()+1)+pid[ov]; u,c=np.unique(key,return_counts=True); B=pd.DataFrame(dict(blob=u//(pid.max()+1),pid=u%(pid.max()+1),ov=c)); B=B[(sz[B.blob]>=8)&B.pid.isin(q.index)]
        found=q[f'frac_{n}_0.5']>=.25; B=B[found.loc[B.pid].values].sort_values('ov',ascending=False)
        # one blob counts for one plant and one plant for one blob; a blob covering several plants gives several rows
        pb=B.drop_duplicates('pid').copy(); cnt=pb.groupby('blob').size(); area=pb.set_index('pid').blob
        ids=np.flatnonzero(sz>=8); ids=ids[ids>0]
        d=pd.DataFrame(dict(net=n,map=m,blob=ids,s=np.log(sz[ids]*g*g*1e4),nplants=cnt.reindex(ids).fillna(0).values)); rows.append(d)
        A.loc[A['map']==m,f'blob_{n}']=A.loc[A['map']==m,'pid'].map(area)
    print(m,round(time.time()-t0),'s',flush=True)
BL=pd.concat(rows,ignore_index=True); A['ls']=np.log(A.area_cm2); A['date']=A['map'].map(lambda m:{'val_beets_1':'220516','val_beets_2':'220601','val_beets_3':'220608','val_maize_1_1':'220518','val_maize_1_2':'220602','val_maize_2_1':'220512','val_maize_2_2':'220518'}.get(m,m.split('_')[2] if m.startswith('train') else ''))
def curve(x,y): # smooth monotone-ish logistic curve
    return make_pipeline(SplineTransformer(n_knots=5,degree=3,knots='quantile',extrapolation='linear'),LogisticRegression(C=1.,max_iter=2000)).fit(np.asarray(x)[:,None],y)
res=[]
for test in ('other date','other field'):
  for n in NETS:
    f=(A[f'frac_{n}_0.5']>=.25).values
    for m in MAPS:
        a=A[A['map']==m].iloc[0]; same=(A.field==a.field); src=(~same) if test=='other field' else (same&(A.date!=a.date)); tgt=A['map']==m
        if src.sum()<50: continue
        sm=set(A['map'][src]); p=curve(A.ls[src],f[src]); b=BL[(BL.net==n)&BL['map'].isin(sm)]; bt=BL[(BL.net==n)&(BL['map']==m)]
        # expected missed plants per blob of a given size: found plants weigh 1/p-1
        S=A[src&f].copy(); S['w']=1/np.clip(p.predict_proba(S.ls.values[:,None])[:,1],.05,1); w=S.groupby(['map',f'blob_{n}']).w.sum(); W=pd.Series(w.values,index=pd.MultiIndex.from_tuples([(i,int(j)) for i,j in w.index])).reindex(pd.MultiIndex.from_arrays([b['map'],b.blob])).fillna(0).values
        fit=lambda y: make_pipeline(SplineTransformer(n_knots=5,degree=2,knots='quantile',extrapolation='constant'),Ridge(alpha=1.)).fit(b.s.values[:,None],y)
        nf=np.clip(fit(b.nplants.values).predict(bt.s.values[:,None]),0,None).sum(); nt=np.clip(fit(W).predict(bt.s.values[:,None]),0,None).sum()
        true=f[tgt].mean(); res.append(dict(test=test,net=n,map=m,true=true,naive=f[src].mean(),labelfree=min(1,nf/max(nt,1e-9)),known_sizes=p.predict_proba(A.ls[tgt].values[:,None])[:,1].mean(),n_true=int(tgt.sum()),n_est=nt,n_blobs=len(bt)))
R=pd.DataFrame(res); R.to_csv(OUT+'/sizeB.csv',index=False); pd.set_option('display.width',220)
for t in R.test.unique(): print('\n',t); print(R[R.test==t].groupby('map')[['true','naive','labelfree','known_sizes','n_true','n_est','n_blobs']].mean().round(3).to_string())
for c in ('naive','labelfree','known_sizes'): R['e_'+c]=(R[c]-R.true).abs()
E=R.groupby(['test','net'])[['e_naive','e_labelfree','e_known_sizes']].mean(); E['cut%']=100*(1-E.e_labelfree/E.e_naive); E['cut_known%']=100*(1-E.e_known_sizes/E.e_naive); E['pass']=(E.e_labelfree<=.10)&(E['cut%']>=30); print('\nMEAN ABSOLUTE ERROR OF RECALL'); print(E.round(3).to_string())
print('\nrank correlation with true recall'); print(R.groupby(['test','net']).apply(lambda d:pd.Series({c:d[c].corr(d.true,method='spearman') for c in('naive','labelfree','known_sizes')}),include_groups=False).round(2).to_string())
print('\nrecall by true size (cm2), per field and date, mean of networks'); A['bin']=pd.cut(A.area_cm2,[0,1,2,4,8,16,32,64,1e9]); A['fm']=np.mean([(A[f'frac_{n}_0.5']>=.25) for n in NETS],0); print(A.pivot_table(index=['field','date'],columns='bin',values='fm',observed=False).round(2).to_string()); print(A.pivot_table(index=['field','date'],columns='bin',values='fm',aggfunc='size',observed=False).to_string())
print('total',round(time.time()-t0),'s')
