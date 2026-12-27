# p7-03: spray simulation with real misses against published miss assumptions (Gate 4)
import os, sys, glob, time, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from numba import njit
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
t0=time.time(); OUT=os.environ.get('P7_OUT3','/kaggle/working')
PR=os.environ.get('P7_PRED') or os.path.dirname(glob.glob('/kaggle/input/**/plants_pred.csv',recursive=True)[0]); PREP=os.environ.get('P7_PREP') or os.path.dirname(glob.glob('/kaggle/input/**/prep/plants.csv',recursive=True)[0])
A=pd.read_csv(PR+'/plants_pred.csv'); NETS=[c[6:] for c in A.columns if c.startswith('pmiss_')]; MAPS=list(dict.fromkeys(A['map'])); rng=np.random.default_rng(7)
DR=int(os.environ.get('P7_DR',20)); CELLS=(.05,.1,.25,.5); MARG=(0.,.05,.1,.2,.3,.5); POS=(0.,.02,.05,.1,.25)
A['r']=np.sqrt(A.area_cm2*1e-4/np.pi)
def fixv(PREP,m,v):
    if m!='train_test_220601_beets': return v
    w=np.load(PREP+'/train_test_220516_beets.npz')['valid']; o=np.zeros_like(v); h=min(v.shape[0],w.shape[0]); k=min(v.shape[1],w.shape[1]); o[:h,:k]=w[:h,:k]; return v&o
@njit(cache=True)
def mark(x,y,r,b,c,x0,y0,nx,ny):
    G=np.zeros((ny,nx),np.bool_)
    for k in range(len(x)):
        R=r[k]+b; X=x[k]-x0; Y=y[k]-y0
        i0=max(0,int((X-R)//c)); i1=min(nx-1,int((X+R)//c)); j0=max(0,int((Y-R)//c)); j1=min(ny-1,int((Y+R)//c))
        for j in range(j0,j1+1):
            dy=max(j*c-Y,0.,Y-(j+1)*c)
            for i in range(i0,i1+1):
                dx=max(i*c-X,0.,X-(i+1)*c)
                if dx*dx+dy*dy<=R*R: G[j,i]=True
    return G
# false-positive blobs per net/map/threshold and valid area
FP={}; NFP={}; INFO={}; PT={}
def cloud(L,k,ox,oy,g):
    # one point per 5x5 px block per object (block centre of mass), every object at least one point
    y,x=np.nonzero(L); l=L[y,x].astype(np.int64); key=l*(L.shape[0]//5+1)*(L.shape[1]//5+1)+(y//5)*(L.shape[1]//5+1)+x//5
    u,i=np.unique(key,return_inverse=True); n=np.bincount(i); return np.bincount(i,l)/n,ox+(np.bincount(i,x)/n+.5)*g,oy-(np.bincount(i,y)/n+.5)*g,np.sqrt(n*g*g/np.pi),n
for m in MAPS:
    z=np.load(f'{PREP}/{m}.npz'); g=float(z['g']); ox,oy=z['origin']; val=fixv(PREP,m,z['valid']); pid=z['pid']; H,W=val.shape
    q=A[A['map']==m]; inv=np.full(pid.max()+1,-1); inv[q.pid.values]=np.arange(len(q)); a=cloud(pid,0,ox,oy,g); j=inv[np.round(a[0]).astype(int)]; ok=j>=0; PT[m]=(j[ok],a[1][ok],a[2][ok],a[3][ok],a[4][ok].astype(float))
    v=val[::14,::14]; INFO[m]=(ox,oy-H*g,W*g,H*g,v[::-1],14*g,val.sum()*g*g)
    for n in NETS:
        w=np.load(f'{PR}/weed_{n}_{m}.npz')['weed']
        for th in (.3,.5,.7):
            L,k=ndi.label((w>=th*255)&val); sz=np.bincount(L.ravel(),minlength=k+1); ids=np.flatnonzero(sz>=8); ids=ids[ids>0]
            if len(ids)==0: FP[n,m,th]=np.zeros((0,3)); continue
            hit=np.asarray(ndi.maximum(pid>0,L,ids)); ids=ids[hit==0]
            a=cloud(np.where(np.isin(L,ids),L,0),k,ox,oy,g); FP[n,m,th]=np.c_[a[1],a[2],a[3]]; NFP[n,m,th]=len(ids)
print('blobs',round(time.time()-t0),'s'); print(pd.DataFrame([(n,m,NFP.get((n,m,.5),0)/INFO[m][6]) for n in NETS for m in MAPS],columns=['net','map','fp']).pivot(index='map',columns='net',values='fp').round(2).to_string())
def vfrac(G,m,c,ox,oy):
    x0,y0,w,h,v,s,_=INFO[m]; ny,nx=G.shape; X=((ox+(np.arange(nx)+.5)*c-x0)/s).astype(int); Y=((oy+(np.arange(ny)+.5)*c-y0)/s).astype(int)
    ok=(X>=0)&(X<v.shape[1]); oj=(Y>=0)&(Y<v.shape[0]); V=np.zeros((ny,nx),bool); V[np.ix_(oj,ok)]=v[np.ix_(Y[oj],X[ok])]; return (G&V).sum()/V.sum()
def run(det,F,q,m,c,b,pos,k):
    x0,y0,w,h=INFO[m][:4]; r=np.random.default_rng(k); ox=x0-r.random()*c; oy=y0-r.random()*c; nx=int(w/c)+2; ny=int(h/c)+2
    J,PX,PY,PRr,PN=PT[m]; d=det[J]; x=np.r_[PX[d],F[:,0]]; y=np.r_[PY[d],F[:,1]]; rr=np.r_[PRr[d],F[:,2]]; G=mark(x,y,rr,b,c,ox,oy,nx,ny); a=r.random()*2*np.pi
    i=np.clip(((PX+pos*np.cos(a)-ox)/c).astype(int),0,nx-1); j=np.clip(((PY+pos*np.sin(a)-oy)/c).astype(int),0,ny-1); return np.bincount(J,PN*G[j,i],len(q))<.5*np.bincount(J,PN,len(q)),vfrac(G,m,c,ox,oy)
rows=[]; per=[]
for df in (.25,1e-9):
  for n in NETS:
    for th in ((.3,.5,.7) if df==.25 else (.5,)):
      mis=(A[f'frac_{n}_{th}']<df).values
      X=np.log1p(A[['dens']].values); p2=np.zeros(len(A)); p1=np.zeros(len(A))
      for m in MAPS:
          s=(A['map']==m).values; p1[s]=mis[s].mean(); p2[s]=LogisticRegression(C=1e3).fit(X[s],mis[s]).predict_proba(X[s])[:,1] if 0<mis[s].mean()<1 else mis[s].mean()
      p3=A[f'pmiss_{n}'].values if (df==.25 and th==.5) else None
      for m in MAPS:
          s=(A['map']==m).values; q=A[s]; F=FP[n,m,th]
          for c in CELLS:
              for b in MARG:
                  for pos in (POS if (th==.5 and df==.25 and b in(0.,.1,.2)) else (0.,)):
                      e=[];a=[]
                      for k in range(8):
                          u,v=run(~mis[s],F,q,m,c,b,pos,k); e.append(u); a.append(v)
                      E={'real':np.mean(e,0)}; AR={'real':np.mean(a)}
                      for nm,p in (('random',p1),('density',p2),('covariates',p3)):
                          if p is None or (pos>0 and nm=='covariates'): continue
                          e=[];a=[]
                          for k in range(DR):
                              u,v=run(rng.random(s.sum())>=p[s],F,q,m,c,b,pos,k); e.append(u); a.append(v)
                          E[nm]=np.mean(e,0); AR[nm]=np.mean(a)
                      e=[];a=[]
                      for k in range(4): u,v=run(np.ones(s.sum(),bool),F[:0],q,m,c,b,pos,k); e.append(u); a.append(v)
                      E['perfect']=np.mean(e,0); AR['perfect']=np.mean(a)
                      rows.append(dict(fdef='25%' if df==.25 else 'any',net=n,th=th,map=m,field=q.field.iloc[0],cell=c,margin=b,pos=pos,n=len(q),miss=mis[s].mean(),**{'esc_'+k:v.mean() for k,v in E.items()},**{'area_'+k:v for k,v in AR.items()}))
                      if th==.5 and pos==0: per.append(pd.DataFrame(dict(fdef='25%' if df==.25 else 'any',net=n,map=m,field=q.field.values,blk=q.blk.values,cell=c,margin=b,**{k:v.astype('float32') for k,v in E.items()})))
    print(df,n,round(time.time()-t0),'s',flush=True)
R=pd.DataFrame(rows); R.to_csv(OUT+'/spray.csv',index=False); Z=pd.concat(per); Z.to_parquet(OUT+'/per_plant.parquet')
pd.set_option('display.width',250); early=[m for m in MAPS]
print('\nper map, 25% rule, p>=0.5, cell 0.25 margin 0.1'); print(R[(R.fdef=='25%')&(R.th==.5)&(R.cell==.25)&(R.margin==.1)&(R.pos==0)].round(3).drop(columns=['fdef','th','cell','margin','pos','field']).to_string())
def boot(d,a,b,nb=1000):
    u,k=np.unique(d.blk.values,return_inverse=True); x=np.bincount(k,d[a].values.astype(float)); y=np.bincount(k,d[b].values.astype(float)); W=rng.multinomial(len(u),np.ones(len(u))/len(u),nb); v=(W@x)/np.maximum(W@y,1e-9); return np.percentile(v,[2.5,97.5])
S=[]
for (fd,n,f,c,b),d in Z.groupby(['fdef','net','field','cell','margin']):
    w=R[(R.fdef==fd)&(R.net==n)&(R.th==.5)&(R.field==f)&(R.cell==c)&(R.margin==b)&(R.pos==0)]; o=dict(fdef=fd,net=n,field=f,cell=c,margin=b,area=np.average(w.area_real,weights=[INFO[m][6] for m in w['map']])*100,real=d.real.mean()*100)
    for nm in ('random','density','covariates'):
        if nm in d and d[nm].notna().all(): l,h=boot(d,nm,'real'); o[nm]=f'{d[nm].mean()*100:.1f} [{d[nm].sum()/max(d.real.sum(),1e-9):.2f}, {l:.2f}-{h:.2f}]'
    o['cell']=str(c); o['margin']=str(b); S.append(o)
S=pd.DataFrame(S); S.to_csv(OUT+'/gate4.csv',index=False)
print('\nGATE 4: escapes %, and predicted/real ratio (95% CI). Pass = ratio <=0.75 for BOTH random and density where area<=70%'); print(S[S.fdef=='25%'].round(1).to_string()); print(S[(S.fdef=='any')&S.cell.isin(['0.1','0.25'])].drop(columns='covariates',errors='ignore').round(1).to_string())
print('\nposition error, escapes % real, th .5'); print((R[(R.fdef=='25%')&(R.th==.5)&R.margin.isin([0,.1,.2])].groupby(['field','cell','margin','pos']).apply(lambda d:np.average(d.esc_real,weights=d.n)*100,include_groups=False).unstack().round(1)).to_string())
print('total',round(time.time()-t0),'s')
