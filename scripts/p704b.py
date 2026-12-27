# p7-04: choosing threshold + margin from a few labelled patches (Gate 5)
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

@njit(cache=True)
def loo(x,y,r,o,F,b,c,x0,y0,nx,ny,N):
    # per cell: -1 none, k>=0 only plant k, -2 several sources or a false positive
    G=np.full((ny,nx),-1,np.int64)
    for k in range(len(x)+len(F)):
        if k<len(x): X=x[k]-x0; Y=y[k]-y0; R=r[k]+b; w=o[k]
        else: X=F[k-len(x),0]-x0; Y=F[k-len(x),1]-y0; R=F[k-len(x),2]+b; w=-2
        i0=max(0,int((X-R)//c)); i1=min(nx-1,int((X+R)//c)); j0=max(0,int((Y-R)//c)); j1=min(ny-1,int((Y+R)//c))
        for j in range(j0,j1+1):
            dy=max(j*c-Y,0.,Y-(j+1)*c)
            for i in range(i0,i1+1):
                dx=max(i*c-X,0.,X-(i+1)*c)
                if dx*dx+dy*dy<=R*R:
                    if G[j,i]==-1: G[j,i]=w
                    elif G[j,i]!=w: G[j,i]=-2
    return G
@njit(cache=True)
def own_cov(G,px,py,pn,J,c,x0,y0,nx,ny,N):
    s=np.zeros(N)
    for k in range(len(px)):
        i=min(max(int((px[k]-x0)/c),0),nx-1); j=min(max(int((py[k]-y0)/c),0),ny-1); w=G[j,i]
        if w!=-1 and w!=J[k]: s[J[k]]+=pn[k]
    return s
FP={}; NFP={}; INFO={}; PT={}
def cloud(L,k,ox,oy,g):
    # one point per 5x5 px block per object (block centre of mass), every object at least one point
    y,x=np.nonzero(L); l=L[y,x].astype(np.int64); key=l*(L.shape[0]//5+1)*(L.shape[1]//5+1)+(y//5)*(L.shape[1]//5+1)+x//5
    u,i=np.unique(key,return_inverse=True); n=np.bincount(i); return np.bincount(i,l)/n,ox+(np.bincount(i,x)/n+.5)*g,oy-(np.bincount(i,y)/n+.5)*g,np.sqrt(n*g*g/np.pi),n
def vfrac(G,m,c,ox,oy):
    x0,y0,w,h,v,s,_=INFO[m]; ny,nx=G.shape; X=((ox+(np.arange(nx)+.5)*c-x0)/s).astype(int); Y=((oy+(np.arange(ny)+.5)*c-y0)/s).astype(int)
    ok=(X>=0)&(X<v.shape[1]); oj=(Y>=0)&(Y<v.shape[0]); V=np.zeros((ny,nx),bool); V[np.ix_(oj,ok)]=v[np.ix_(Y[oj],X[ok])]; return (G&V).sum()/V.sum()

THS=(.1,.2,.3,.5,.7); MG=(0.,.05,.1,.15,.2,.3,.4,.5); CS=(.1,.25,.5); AL=.05; NSPL=int(os.environ.get('P7_SPL',200)); GR=4
from scipy.spatial import cKDTree
def grids(m,c,k):
    x0,y0,w,h=INFO[m][:4]; r=np.random.default_rng(k); return x0-r.random()*c,y0-r.random()*c,int(w/c)+2,int(h/c)+2
allr=[]
for m in MAPS:
    z=np.load(f'{PREP}/{m}.npz'); g=float(z['g']); ox,oy=z['origin']; val=fixv(PREP,m,z['valid']); pid=z['pid']; H,W=val.shape; q=A[A['map']==m].reset_index(drop=True); N=len(q)
    v=val[::14,::14]; INFO[m]=(ox,oy-H*g,W*g,H*g,v[::-1],14*g,val.sum()*g*g); inv=np.full(pid.max()+1,-1); inv[q.pid.values]=np.arange(N); a=cloud(pid,0,ox,oy,g); j=inv[np.round(a[0]).astype(int)]; ok=j>=0; J,PX,PY,PR_,PN=j[ok],a[1][ok],a[2][ok],a[3][ok],a[4][ok].astype(float); tot=np.bincount(J,PN,N)
    blk=pd.factorize(np.floor(q.x/2).astype(int).astype(str)+'_'+np.floor(q.y/2).astype(int).astype(str))[0]; nb=blk.max()+1; dens=np.log1p(q.dens.values)
    for n in NETS:
        w=np.load(f'{PR}/weed_{n}_{m}.npz')['weed']; ESC={};AREA={};LOO={};FOUND={}
        for th in THS:
            L,k=ndi.label((w>=th*255)&val); sz=np.bincount(L.ravel(),minlength=k+1); keep=sz>=8; keep[0]=False; B=keep[L]
            fr=np.asarray(ndi.mean(B,pid,q.pid.values)); det=fr>=.25; FOUND[th]=det; ids=np.flatnonzero(keep); hit=np.asarray(ndi.maximum(pid>0,L,ids)) if len(ids) else np.array([]); ids=ids[hit==0]
            F=np.zeros((0,3)) if len(ids)==0 else np.c_[cloud(np.where(np.isin(L,ids),L,0),k,ox,oy,g)[1:4]]
            d=det[J]; x=np.r_[PX[d],F[:,0]]; y=np.r_[PY[d],F[:,1]]; r=np.r_[PR_[d],F[:,2]]
            for c in CS:
                for b in MG:
                    e=np.zeros(N); ar=0; lo=np.zeros(N)
                    for k_ in range(GR):
                        gx,gy,nx,ny=grids(m,c,k_); G=mark(x,y,r,b,c,gx,gy,nx,ny); i=np.clip(((PX-gx)/c).astype(int),0,nx-1); jj=np.clip(((PY-gy)/c).astype(int),0,ny-1)
                        e+=np.bincount(J,PN*G[jj,i],N)<.5*tot; ar+=vfrac(G,m,c,gx,gy)
                        # leave-one-out: would a detected weed still be sprayed had it been missed? (what a random-miss planner can see)
                        own=loo(PX[d],PY[d],PR_[d],J[d],F,b,c,gx,gy,nx,ny,N)
                        lo+=own_cov(own,PX,PY,PN,J,c,gx,gy,nx,ny,N)<.5*tot
                    ESC[th,c,b]=e/GR; AREA[th,c,b]=ar/GR; LOO[th,c,b]=lo/GR
        for c in CS:
            keys=[(th,c,b) for th in THS for b in MG]; E=np.stack([ESC[k] for k in keys]); ARv=np.array([AREA[k] for k in keys]); LO=np.stack([LOO[k] for k in keys]); D=np.stack([FOUND[k[0]] for k in keys])
            BE=np.stack([np.bincount(blk,v_,nb) for v_ in E]); bn=np.bincount(blk,minlength=nb)
            for K in (5,10,20):
                if nb<2*K: continue
                for s in range(NSPL):
                    r=np.random.default_rng(s); cb=np.zeros(nb,bool); cb[r.permutation(nb)[:K]]=True; ci=cb[blk]; ev=~ci; ne=ev.sum()
                    if ci.sum()<10 or ne<10: continue
                    pick={}
                    mr=1-D[:,ci].mean(1)
                    # random-miss planner: escape = miss rate x share of detected weeds left uncovered when removed
                    un=np.where(D,LO,0).sum(1)/np.maximum(D.sum(1),1); pick['random']=mr*un
                    # density planner: miss probability as logistic function of local density of detected weeds
                    P=[]
                    for ti,th in enumerate(THS):
                        dt=FOUND[th]; mi=~dt[ci]
                        P.append(LogisticRegression(C=1.).fit(dens[ci,None],mi).predict_proba(dens[:,None])[:,1] if 0<mi.mean()<1 else np.full(N,mi.mean()))
                    pk=np.stack([P[THS.index(k[0])] for k in keys]); od=np.where(D,pk/np.clip(1-pk,.02,1),0); pick['density']=mr*(od*LO).sum(1)/np.maximum(od.sum(1),1e-9)
                    t0_=bn[cb].sum(); Mb=np.stack([np.bincount(blk,(~FOUND[k[0]]).astype(float),nb)[cb] for k in keys]); r0=Mb.sum(1)/t0_; d0=Mb-r0[:,None]*bn[cb][None]; s0=np.sqrt(K/(K-1)*(d0**2).sum(1))/t0_; ub=np.minimum(1,r0+1.28*s0+.5/t0_)
                    pick['random+bound']=ub*un; pick['density+bound']=pick['density']/np.maximum(mr,1e-9)*ub
                    es=BE[:,cb]; t_=bn[cb].sum(); pick['direct']=es.sum(1)/t_
                    # block jackknife upper bound (one-sided 90%)
                    rt=es.sum(1)/t_; dv=es-rt[:,None]*bn[cb][None]; se=np.sqrt(K/(K-1)*(dv**2).sum(1))/t_; pick['direct+bound']=rt+1.28*se+.5/t_
                    er=E[:,ev].mean(1)
                    for nm,p in pick.items():
                        okk=np.flatnonzero(p<=AL); i=okk[np.argmin(ARv[okk])] if len(okk) else -1
                        allr.append((n,m,c,K,nm,er[i] if i>=0 else 0.,ARv[i] if i>=0 else 1.,p[i] if i>=0 else 0.,i<0))
                    for nm,(th,b) in dict(fix0=(.5,0.),fix10=(.5,.1),fix20=(.5,.2),fix30=(.5,.3),fix50=(.5,.5),low3_0=(.3,0.),low1_0=(.1,0.),low1_10=(.1,.1),low1_20=(.1,.2),low1_30=(.1,.3)).items():
                        i=keys.index((th,c,b)); allr.append((n,m,c,K,nm,er[i],ARv[i],np.nan,False))
                    i=np.flatnonzero(er<=AL); i=i[np.argmin(ARv[i])] if len(i) else -1; allr.append((n,m,c,K,'oracle',er[i] if i>=0 else 0.,ARv[i] if i>=0 else 1.,np.nan,i<0))
    print(m,round(time.time()-t0),'s',flush=True)
Q=pd.DataFrame(allr,columns=['net','map','cell','K','rule','esc','area','pred','broadcast']); Q['field']=np.where(Q['map'].str.contains('beets'),'beets','maize'); Q.to_parquet(OUT+'/rule_splits.parquet')
pm=Q.groupby(['net','map','field','cell','K','rule']).agg(esc=('esc','mean'),safe=('esc',lambda s:(s<=AL).mean()),area=('area','mean'),pred=('pred','mean'),broad=('broadcast','mean')).reset_index(); pm.to_csv(OUT+'/rule_maps.csv',index=False)
pd.set_option('display.width',250)
print('\nGATE 5: mean over maps and networks'); print((pm.groupby(['cell','K','rule'])[['esc','safe','area','pred','broad']].mean()*100).round(1).to_string())
print('\nK=10, cell 0.25, per map (mean of nets): escapes %'); s=pm[(pm.K==10)&(pm.cell==.25)]; print((s.pivot_table(index='map',columns='rule',values='esc')*100).round(1).to_string()); print('safe %'); print((s.pivot_table(index='map',columns='rule',values='safe')*100).round(0).to_string()); print('area %'); print((s.pivot_table(index='map',columns='rule',values='area')*100).round(1).to_string())
print('total',round(time.time()-t0),'s')
