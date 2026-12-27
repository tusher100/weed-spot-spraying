# p7-14a: DEVELOPMENT. Three networks together (ensemble) and small variants of the score, CognitiveWeeding maps
import os, sys, glob, time, numpy as np, pandas as pd, warnings, cv2
warnings.filterwarnings('ignore')
t0=time.time(); OUT=os.environ.get('P7_OUT3','/kaggle/working'); pd.set_option('display.width',250)
al=glob.glob('/kaggle/input/**/plants_pred.csv',recursive=True)
P0=os.environ.get('P7_PRED') or [os.path.dirname(p) for p in al if 'p7-02' in p][0]; P1=os.environ.get('P7_PRED1') or [os.path.dirname(p) for p in al if 'p7-07' in p][0]
PREP=os.environ.get('P7_PREP') or os.path.dirname(glob.glob('/kaggle/input/**/prep/plants.csv',recursive=True)[0])
A=pd.read_csv(P0+'/plants_pred.csv'); NETS=[c[6:] for c in A.columns if c.startswith('pmiss_')]; MAPS=list(dict.fromkeys(A['map'])); BASE=list(NETS); NETS=BASE+['ens']
def Lw(P,n,m): return np.mean([np.load(f'{P}/weed_{b}_{m}.npz')['weed'].astype('float32')/255 for b in (BASE if n=='ens' else [n])],0)
def Ld(P,n,m):
    o=[]
    for b in (BASE if n=='ens' else [n]):
        d=0
        for f in glob.glob(f'{P}/pred_{b}_f*_{m}.npz'): d=np.maximum(d,np.load(f)['dens'])
        o.append(np.where(d>0,np.exp(d/10.)*1e-9,0).astype('float32'))
    return np.mean(o,0)
S=2; MG=(0.,.05,.1,.15,.2,.3); SIG=(0.,.02); NSH=8; NB=int(os.environ.get('P7_NB',200)); LV=(.02,.05,.1); fld=lambda m:'beets' if 'beets' in m else 'maize'
def fixv(m,v):
    if m!='train_test_220601_beets': return v
    w=np.load(PREP+'/train_test_220516_beets.npz')['valid']; o=np.zeros_like(v); h=min(v.shape[0],w.shape[0]); k=min(v.shape[1],w.shape[1]); o[:h,:k]=w[:h,:k]; return v&o
def blk(a,f):
    h,w=a.shape[0]//S*S,a.shape[1]//S*S; return f(f(a[:h,:w].reshape(h//S,S,w//S,S),3),1)
def crit(J,C,w,s,N):  # highest cut at which at least half of the plant is still sprayed
    o=np.lexsort((-s[C],J)); j,v,p=J[o],s[C[o]],w[o]; cs=np.cumsum(p); st=np.r_[0,np.flatnonzero(np.diff(j))+1]; base=np.r_[0,cs[st[1:]-1]]; run=cs-np.repeat(base,np.diff(np.r_[st,len(j)])); idx=np.flatnonzero(run>=.5-1e-9)
    out=np.full(N,-np.inf); jj,f=np.unique(j[idx],return_index=True); out[jj]=v[idx[f]]; return out
def curve(cr,wp,s,wa,L):
    o=np.argsort(cr); cw=np.cumsum(wp[o]); so=np.argsort(-s); sa=np.r_[0,np.cumsum(wa[so])]/wa.sum(); ss=-s[so]; r=[]
    for a in L:
        t=cr[o][min(np.searchsorted(cw,a*cw[-1]+1e-9),len(o)-1)]; r.append(sa[np.searchsorted(ss,-t,side='right')])
    return r
rows=[]; boot={}; cal=[]
for m in MAPS:
    z=np.load(f'{PREP}/{m}.npz'); g=float(z['g']); val=fixv(m,z['valid']); pid=z['pid']*val; H,W=val.shape; ox,oy=z['origin']; q=A[A['map']==m].reset_index(drop=True); Np=len(q)
    inv=np.full(max(pid.max(),q.pid.max())+1,-1); inv[q.pid.values]=np.arange(Np); yy,xx=np.nonzero(pid); J=inv[pid[yy,xx]]; k=J>=0; yy,xx,J=yy[k],xx[k],J[k]; tot=np.bincount(J,minlength=Np).astype(float); has=tot>0
    V=blk(val.astype('float32'),np.mean); vh,vw=V.shape; sg=g*S; pb=np.floor(q.x.values/2).astype(int)*100003+np.floor(q.y.values/2).astype(int); true=np.bincount(yy//S*vw+0,minlength=1)
    SM={}
    def simple(P,n,tag):
        w=cv2.blur(Lw(P,n,m),(3,3))*val; wm=blk(w,np.max); wa=blk(w,np.mean)
        for b in MG:
            r=int(round(b/sg)); SM[n,f'{tag}_margin{b}']=('max',wm if r==0 else cv2.dilate(wm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))))
        SM[n,f'{tag}_mean']=('sum',wa)
    for n in NETS:
        simple(P0,n,'seg'); 
        simple(P1,n,'own'); d=Ld(P1,n,m)*val; D=blk(d,np.sum); cal.append(dict(map=m,net=n,true=int(has.sum()),predicted=float(D.sum())))
        SM[n,'count']=('sum',D); SM[n,'v_blur1']=('sum',cv2.GaussianBlur(D,(0,0),.01/sg)); W1=blk(cv2.blur(Lw(P1,n,m),(3,3))*val,np.mean); SM[n,'v_max']=('max',cv2.GaussianBlur(D,(0,0),.01/sg)); SM[n,'v_sum']=('sum',D/D.mean()+W1/W1.mean()); Z0=Lw(P0,n,m)*val; W0=blk(cv2.blur(Z0,(3,3)),np.mean); SM[n,'v_sum0']=('sum',D/D.mean()+W0/W0.mean())
        for s in SIG[1:]: SM[n,f'count_blur{s}']=('sum',cv2.GaussianBlur(D,(0,0),s/sg))
    for c in (.1,):
        nx=int(W*g/c)+1; ny=int(H*g/c)+1; N=nx*ny; sy=np.minimum(((np.arange(vh)+.5)*sg/c).astype(int),ny-1); sx=np.minimum(((np.arange(vw)+.5)*sg/c).astype(int),nx-1); si=(sy[:,None]*nx+sx[None]).ravel()
        cnt=np.bincount(si,minlength=N).astype(float); va=np.bincount(si,V.ravel(),N)/np.maximum(cnt,1); va=np.where(va>=.5,va,0); od=np.argsort(si,kind='stable'); st=np.flatnonzero(np.r_[True,np.diff(si[od])>0]); us=si[od][st]; ce=np.flatnonzero(va>0); cy,cx=np.divmod(ce,nx)
        cb_=np.floor((ox+(cx+.5)*c)/2).astype(int)*100003+np.floor((oy-(cy+.5)*c)/2).astype(int); ub=np.unique(np.r_[pb,cb_]); pi=np.searchsorted(ub,pb); cb=np.searchsorted(ub,cb_); r=np.random.default_rng(1); WB=np.vstack([np.ones(len(ub)),r.multinomial(len(ub),np.ones(len(ub))/len(ub),NB)])
        sc={}
        for key,(how,a) in SM.items():
            if how=='max': v=np.zeros(N); v[us]=np.maximum.reduceat(a.ravel()[od],st)
            else: v=np.bincount(si,a.ravel(),N)/np.maximum(cnt,1)
            sc[key]=v
        for sig in SIG:
            sh=np.zeros((1,2)) if sig==0 else np.random.default_rng(3).normal(0,sig,(NSH,2)); sh=sh if sig==0 else np.r_[sh,-sh]; T=[]
            for dx,dy in sh:   # whole spray map shifted against the field
                a,b=np.floor(((yy+.5)*g+dy)/c).astype(int),np.floor(((xx+.5)*g+dx)/c).astype(int); T.append(np.clip(a,0,ny-1).astype(np.int64)*nx+np.clip(b,0,nx-1))
            G=[]
            for w_ in T:
                u,i=np.unique(J.astype(np.int64)*N+w_,return_inverse=True); G.append((u//N,u%N,np.bincount(i)/tot[u//N]))
            K=dict(sc)
            if sig==0: K[NETS[0],'perfect']=np.bincount(G[0][1],G[0][2],N)
            for (n,nm),s in K.items():
                if nm.startswith('count_blur') and nm!=f'count_blur{sig}': continue
                s=np.where(va>0,s,-1.); cr=np.concatenate([crit(*x,s,Np)[has] for x in G]); cr=np.where(cr<0,s[ce].min(),cr); w1=np.tile(pi[has],len(G)); v=curve(cr,np.ones(len(cr)),s[ce],va[ce],LV)
                boot[m,c,sig,n,nm]=np.array([curve(cr,W_[w1]*1.,s[ce],va[ce]*W_[cb],(.05,))[0] for W_ in WB]); rows.append(dict(map=m,cell=c,sigma=sig,net=n,rule=nm,area2=v[0],area5=v[1],area10=v[2]))
    print(m,round(time.time()-t0),'s',flush=True)
R=pd.DataFrame(rows); R.to_csv(OUT+'/area_at_escape.csv',index=False); np.savez_compressed(OUT+'/boot.npz',**{'|'.join(map(str,k)):v for k,v in boot.items()})
short=lambda x:x.replace('train_test_','').replace('_','')
print('\nNUMBER OF WEEDS, predicted / true'); K=pd.DataFrame(cal); K['ratio']=K.predicted/K.true; print(K.pivot(index='net',columns='map',values='ratio').round(2).rename(columns=short).to_string())
for c in (.1,):
    for sig in SIG: print(f'\nSPRAYED AREA % at 5% escapes, cell {c} m, position error SD {sig} m (mean of networks)'); print((R[(R.cell==c)&(R.sigma==sig)].pivot_table(index='rule',columns='map',values='area5')*100).round(1).rename(columns=short).to_string())
print('\nGATE: relative change in area; negative = less spraying. Baseline = best simple rule per map with hindsight')
for c in (.1,):
    real=[m for m in MAPS if boot[m,c,0.,NETS[0],'perfect'][0]<.5]
    for sig in SIG:
        for nm,tag in ([(f'count_blur{sig}','seg')] if sig else [(v,'seg') for v in ['count','v_blur1','v_max','v_sum','v_sum0']]+[('count','own')]):
            for n in NETS:
                t=[]
                for f in ('maize','beets','all','large maps'):
                    ms=[m for m in real if f=='all' or f==fld(m) or (f=='large maps' and m.startswith('train') and 'cirsium' not in m)]; ms=[m for m in ms if (m,c,sig,n,nm) in boot]
                    if not ms: continue
                    dl=np.mean([boot[m,c,sig,n,nm]/np.min([boot[m,c,sig,n,f'{tag}_{b}'] for b in [f'margin{b}' for b in MG]+['mean']],0)-1 for m in ms],0)*100; t.append(f'{f} {dl[0]:+.1f} ({np.percentile(dl[1:],2.5):+.1f} to {np.percentile(dl[1:],97.5):+.1f})')
                print(f'cell {c} SD {sig} {nm:14s} vs {tag:4s}{n:7s}','  '.join(t))
print('total',round(time.time()-t0),'s')
