# p7-06: rank spray cells by expected weeds (seen + unseen) instead of "detected weed + margin"
import os, sys, glob, time, numpy as np, pandas as pd, warnings, cv2
warnings.filterwarnings('ignore')
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingRegressor
t0=time.time(); OUT=os.environ.get('P7_OUT3','/kaggle/working'); pd.set_option('display.width',250)
PR=os.environ.get('P7_PRED') or os.path.dirname(glob.glob('/kaggle/input/**/plants_pred.csv',recursive=True)[0]); PREP=os.environ.get('P7_PREP') or os.path.dirname(glob.glob('/kaggle/input/**/prep/plants.csv',recursive=True)[0])
A=pd.read_csv(PR+'/plants_pred.csv'); NETS=[c[6:] for c in A.columns if c.startswith('pmiss_')]; MAPS=list(dict.fromkeys(A['map'])); LOC=dict(zip(A['map'],A['loc']))
CS=(.1,.25); MG=(0.,.05,.1,.15,.2,.3,.4,.5); S=4; NB=int(os.environ.get('P7_NB',300)); AL=.05
def fixv(m,v):
    if m!='train_test_220601_beets': return v
    w=np.load(PREP+'/train_test_220516_beets.npz')['valid']; o=np.zeros_like(v); h=min(v.shape[0],w.shape[0]); k=min(v.shape[1],w.shape[1]); o[:h,:k]=w[:h,:k]; return v&o
Z={}; B={}
for m in MAPS:
    z=np.load(f'{PREP}/{m}.npz'); g=float(z['g']); H,W=z['lab'].shape; o=z['origin']; b=(o[0],o[1]-H*g,o[0]+W*g,o[1]); q=B.get(LOC[m]); B[LOC[m]]=b if q is None else (min(b[0],q[0]),min(b[1],q[1]),max(b[2],q[2]),max(b[3],q[3]))
def fold(m,x,y):   # same folds as in training
    l=LOC[m]; b=B[l]; R=(x>(b[0]+b[2])/2).astype(int); U=(y>(b[1]+b[3])/2).astype(int)
    if l in('maize_main','beets_main'): return R+2*U
    if l=='cirsium': return 1+R
    return np.full(len(x),{'beets_val':2,'maize_val1':3,'maize_val2':0}[l])
def blk(a,f):
    h,w=a.shape[0]//S*S,a.shape[1]//S*S; return f(f(a[:h,:w].reshape(h//S,S,w//S,S),3),1)
gs=lambda a,s: cv2.GaussianBlur(a.astype('float32'),(0,0),s,borderType=cv2.BORDER_REFLECT)
CELL={}; WE={}
for m in MAPS:
    z=np.load(f'{PREP}/{m}.npz'); g=float(z['g']); val=fixv(m,z['valid']); pid=z['pid']; H,W=val.shape; ox,oy=z['origin']; im=z['im'].astype('float32')
    q=A[A['map']==m].reset_index(drop=True); inv=np.full(max(pid.max(),q.pid.max())+1,-1); inv[q.pid.values]=np.arange(len(q)); yy,xx=np.nonzero(pid*val); J=inv[pid[yy,xx]]; k=J>=0; yy,xx,J=yy[k],xx[k],J[k]; tot=np.bincount(J,minlength=len(q)).astype(float)
    s=im.sum(2)+1e-3; exg=cv2.blur((2*im[...,1]-im[...,0]-im[...,2])/s,(3,3)); med=np.median(exg[val][::7]); mad=np.median(np.abs(exg[val][::7]-med))+1e-6; ex=(exg-med)/mad; bright=cv2.blur(im.mean(2),(3,3)); del im
    V=blk(val.astype('float32'),np.mean); vh,vw=V.shape; sg=g*S; gn=(ex>6).astype('float32')
    exm=blk(ex,np.max); gm=blk(gn,np.mean)
    P={}
    for n in NETS:
        w=cv2.blur(np.load(f'{PR}/weed_{n}_{m}.npz')['weed'].astype('float32')/255,(3,3))*val; cr=np.zeros((H,W),'uint8')
        for f in glob.glob(f'{PR}/pred_{n}_f*_{m}.npz'): cr=np.maximum(cr,np.load(f)['crop'])
        wm=blk(w,np.max); wa=blk(w,np.mean); c_=blk(cr.astype('float32')/255,np.mean); un=gm*(1-np.clip(c_+wa,0,1))
        F={}
        for b in MG[1:]:
            r=int(round(b/sg)); K_=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)); F[f'mx{b}']=cv2.dilate(wm,K_)
        F['mx0.0']=wm
        for sc in (.05,.1,.25,.5,1.,2.):
            nv=gs(V,sc/sg)+1e-3; F[f'g{sc}']=gs(wa,sc/sg)/nv; F[f'd{sc}']=gs((wm>.3).astype('float32'),sc/sg)/nv
            if sc>=.1 and sc<=1: F[f'u{sc}']=gs(un,sc/sg)/nv; F[f'l{sc}']=gs(((wm>.05)&(wm<=.3)).astype('float32'),sc/sg)/nv
            if sc<=.25: F[f'c{sc}']=gs(c_,sc/sg)/nv
        F['cellmean']=wa; F['un']=un; F['ex']=np.where(c_>.3,0,exm); P[n]=F
    for c in CS:
        ci=lambda a: np.floor(a*g/c).astype(int); nx=int(W*g/c)+1; ny=int(H*g/c)+1
        sy=np.minimum(((np.arange(vh)+.5)*sg/c).astype(int),ny-1); sx=np.minimum(((np.arange(vw)+.5)*sg/c).astype(int),nx-1); si=(sy[:,None]*nx+sx[None]).ravel(); N=nx*ny
        cnt=np.bincount(si,minlength=N).astype(float); va=np.bincount(si,V.ravel(),N)/np.maximum(cnt,1); od=np.argsort(si,kind='stable'); st=np.flatnonzero(np.r_[True,np.diff(si[od])>0]); us=si[od][st]
        wc=np.minimum(np.floor((yy+.5)*g/c).astype(int),ny-1)*nx+np.minimum(np.floor((xx+.5)*g/c).astype(int),nx-1)
        u,i=np.unique(J.astype(np.int64)*N+wc,return_inverse=True); pw=np.bincount(i)/tot[u//N]; WE[m,c]=(u//N,u%N,pw)
        tgt=np.bincount(u%N,pw,N); ok=va>=.5; cx=(np.arange(N)%nx+.5)*c; cy=(np.arange(N)//nx+.5)*c; X,Y=ox+cx,oy-cy
        for n in NETS:
            D={}
            for a,f in P[n].items():
                fr=f.ravel()
                if a[:2]=='mx' or a=='ex': v=np.zeros(N); v[us]=np.maximum.reduceat(fr[od],st)
                else: v=np.bincount(si,fr,N)/np.maximum(cnt,1)
                D[a]=v.astype('float32')
            D=pd.DataFrame(D); D['y']=tgt; D['va']=np.where(ok,va,0); D['fold']=fold(m,X,Y); D['b2']=np.floor(X/2).astype(int)*100003+np.floor(Y/2).astype(int); CELL[m,c,n]=D
    A.loc[A['map']==m,'tot']=tot
    print(m,round(time.time()-t0),'s',flush=True)
FE=[f for f in CELL[MAPS[0],CS[0],NETS[0]].columns if f not in('y','va','fold','b2')]; FP=[f for f in FE if f[0] in 'mgdl' or f=='cellmean']   # FP = network probability only
def fit(tr,fe):
    X=pd.concat([d for d in tr]); w=np.concatenate([np.full(len(d),1/len(d)) for d in tr]); y=X.y.values/X.y.mean()
    return HistGradientBoostingRegressor(loss='poisson',max_iter=250,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,random_state=0).fit(X[fe],y,sample_weight=w/w.mean())
fld=lambda m:'beets' if 'beets' in m else 'maize'
SC={}
for c in CS:
    for n in NETS:
        for m in MAPS: SC[m,c,n]={f'margin{b}':CELL[m,c,n][f'mx{b}'].values for b in MG}|{f'smooth{s}':CELL[m,c,n][f'g{s}'].values for s in(.05,.1,.25)}|{'cellmean':CELL[m,c,n]['cellmean'].values}|{'perfect':CELL[m,c,n].y.values}
        for nm,fe in (('risk',FE),('risk_prob',FP)):
            for k in range(4):
                M=fit([d[(d.va>0)&(d.fold!=k)] for m in MAPS for d in [CELL[m,c,n]] if ((d.va>0)&(d.fold!=k)).sum()>50],fe)
                for m in MAPS:
                    d=CELL[m,c,n]; a=SC[m,c,n].setdefault(nm,np.zeros(len(d))); i=(d.fold==k).values
                    if i.any(): a[i]=M.predict(d.loc[i,fe])
            for f in ('maize','beets'):    # other-field test
                M=fit([d[d.va>0] for m in MAPS if fld(m)!=f for d in [CELL[m,c,n]]],fe)
                for m in MAPS:
                    if fld(m)==f: SC[m,c,n][nm+'_otherfield']=M.predict(CELL[m,c,n][fe])
        print('fit',c,n,round(time.time()-t0),'s',flush=True)
def crit(J,C,w,s,N):  # highest cut at which at least half of the plant is still sprayed
    o=np.lexsort((-s[C],J)); j,v,p=J[o],s[C[o]],w[o]; cs=np.cumsum(p); st=np.r_[0,np.flatnonzero(np.diff(j))+1]; base=np.r_[0,cs[st[1:]-1]]; run=cs-np.repeat(base,np.diff(np.r_[st,len(j)])); h=run>=.5-1e-9
    out=np.full(N,-1.); idx=np.flatnonzero(h); jj,f=np.unique(j[idx],return_index=True); out[jj]=v[idx[f]]; return out
def area(cr,wp,s,wa,al):
    o=np.argsort(cr); cw=np.cumsum(wp[o]); k=np.searchsorted(cw,al*cw[-1]+1e-9); t=cr[o][min(k,len(o)-1)]; return wa[s>=t].sum()/wa.sum()
rows=[]; boot={}
for m in MAPS:
    q=A[A['map']==m].reset_index(drop=True); N=len(q); pb=(np.floor(q.x/2).astype(int)*100003+np.floor(q.y/2).astype(int)).values
    for c in CS:
        J,C,w=WE[m,c]; tot_ok=np.bincount(J,minlength=N)>0
        for n in NETS:
            d=CELL[m,c,n]; ce=np.flatnonzero(d.va.values>0); ub=np.unique(np.r_[pb,d.b2.values[ce]]); pi=np.searchsorted(ub,pb); cb=np.searchsorted(ub,d.b2.values[ce]); r=np.random.default_rng(1); WB=np.vstack([np.ones(len(ub)),r.multinomial(len(ub),np.ones(len(ub))/len(ub),NB)])
            for nm,s in SC[m,c,n].items():
                s=np.where(d.va.values>0,s,-2.); cr=crit(J,C,w,s,N); cr=np.where(cr<-1,s[ce].min(),cr); V_=d.va.values[ce]; v=[area(cr[tot_ok],W_[pi][tot_ok]*1.,s[ce],V_*W_[cb],AL) for W_ in WB]; boot[m,c,n,nm]=np.array(v)
                rows.append(dict(map=m,cell=c,net=n,rule=nm,area5=v[0],area10=area(cr[tot_ok],np.ones(tot_ok.sum()),s[ce],V_,.1),area2=area(cr[tot_ok],np.ones(tot_ok.sum()),s[ce],V_,.02)))
    print('eval',m,round(time.time()-t0),'s',flush=True)
R=pd.DataFrame(rows); R.to_csv(OUT+'/area_at_escape.csv',index=False); np.savez_compressed(OUT+'/boot.npz',**{'|'.join(map(str,k)):v for k,v in boot.items()})
print('\nSPRAYED AREA % when exactly 5% of weeds escape (mean of networks)')
for c in CS: print('\ncell',c); print((R[R.cell==c].pivot_table(index='rule',columns='map',values='area5')*100).round(1).rename(columns=lambda x:x.replace('train_test_','').replace('_','')).to_string())
print('\nGATE A: relative change in area against the best simple rule (margins 0-50 cm or mean weed share per cell, picked per map with hindsight). Negative = less spraying')
for c in CS:
    real=[m for m in MAPS if np.mean([boot[m,c,n,'perfect'][0] for n in NETS])<.5]; print('\ncell',c,'maps where perfect detection sprays <50%:',real)
    for nm in ('risk','risk_prob','risk_otherfield','risk_prob_otherfield','smooth0.05','smooth0.1','smooth0.25'):
        for n in NETS:
            t=[]
            for f in ('maize','beets','all'):
                ms=[m for m in real if f in('all',fld(m))]
                if not ms: continue
                dl=np.mean([boot[m,c,n,nm]/np.min([boot[m,c,n,b] for b in [f'margin{b}' for b in MG]+['cellmean']],0)-1 for m in ms],0)*100; t.append(f'{f} {dl[0]:+.1f} ({np.percentile(dl[1:],2.5):+.1f} to {np.percentile(dl[1:],97.5):+.1f})')
            print(f'{nm:22s}{n:7s}','  '.join(t))
print('total',round(time.time()-t0),'s')
