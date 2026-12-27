# p7-09: safe cutoff from a few labelled 2 x 2 m patches; the same safety allowance for the new map and for the simple rules
import os, sys, glob, time, numpy as np, pandas as pd, warnings, cv2
warnings.filterwarnings('ignore')
t0=time.time(); OUT=os.environ.get('P7_OUT3','/kaggle/working'); pd.set_option('display.width',250)
al=glob.glob('/kaggle/input/**/plants_pred.csv',recursive=True)
P0=os.environ.get('P7_PRED') or [os.path.dirname(p) for p in al if 'p7-02' in p][0]; P1=os.environ.get('P7_PRED1') or [os.path.dirname(p) for p in al if 'p7-07' in p][0]
PREP=os.environ.get('P7_PREP') or os.path.dirname(glob.glob('/kaggle/input/**/prep/plants.csv',recursive=True)[0])
A=pd.read_csv(P0+'/plants_pred.csv'); NETS=[c[6:] for c in A.columns if c.startswith('pmiss_')]; MAPS=list(dict.fromkeys(A['map']))
KS_=(5,10,20) if not os.environ.get("P7_SPL") else (3,4); S=2; MG=(0.,.05,.1,.15,.2,.3); SIG=(0.,.02); NSH=4; NSPL=int(os.environ.get('P7_SPL',200)); Q_=np.r_[0,np.geomspace(.004,1,70)]; LV=(.02,.05,.1); fld=lambda m:'beets' if 'beets' in m else 'maize'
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
allr=[]; cal=[]
for m in MAPS:
    z=np.load(f'{PREP}/{m}.npz'); g=float(z['g']); val=fixv(m,z['valid']); pid=z['pid']*val; H,W=val.shape; ox,oy=z['origin']; q=A[A['map']==m].reset_index(drop=True); Np=len(q)
    inv=np.full(max(pid.max(),q.pid.max())+1,-1); inv[q.pid.values]=np.arange(Np); yy,xx=np.nonzero(pid); J=inv[pid[yy,xx]]; k=J>=0; yy,xx,J=yy[k],xx[k],J[k]; tot=np.bincount(J,minlength=Np).astype(float); has=tot>0
    V=blk(val.astype('float32'),np.mean); vh,vw=V.shape; sg=g*S; pb=np.floor(q.x.values/2).astype(int)*100003+np.floor(q.y.values/2).astype(int); true=np.bincount(yy//S*vw+0,minlength=1)
    SM={}
    def simple(P,n,tag):
        w=cv2.blur(np.load(f'{P}/weed_{n}_{m}.npz')['weed'].astype('float32')/255,(3,3))*val; wm=blk(w,np.max); wa=blk(w,np.mean)
        for b in MG:
            r=int(round(b/sg)); SM[n,f'{tag}_margin{b}']=('max',wm if r==0 else cv2.dilate(wm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))))
        SM[n,f'{tag}_mean']=('sum',wa)
    for n in NETS:
        simple(P0,n,'seg'); 
        if not os.path.exists(f'{P1}/weed_{n}_{m}.npz'): continue
        simple(P1,n,'own'); d=np.zeros((H,W),'uint8')
        for f in glob.glob(f'{P1}/pred_{n}_f*_{m}.npz'): d=np.maximum(d,np.load(f)['dens'])
        d=np.where(d>0,np.exp(d/10.)*1e-9,0).astype('float32')*val; D=blk(d,np.sum); cal.append(dict(map=m,net=n,true=int(has.sum()),predicted=float(D.sum())))
        SM[n,'count']=('sum',D)
        for s in SIG[1:]: SM[n,f'count_blur{s}']=('sum',cv2.GaussianBlur(D,(0,0),s/sg))
    for c in (.1,):
        nx=int(W*g/c)+1; ny=int(H*g/c)+1; N=nx*ny; sy=np.minimum(((np.arange(vh)+.5)*sg/c).astype(int),ny-1); sx=np.minimum(((np.arange(vw)+.5)*sg/c).astype(int),nx-1); si=(sy[:,None]*nx+sx[None]).ravel()
        cnt=np.bincount(si,minlength=N).astype(float); va=np.bincount(si,V.ravel(),N)/np.maximum(cnt,1); va=np.where(va>=.5,va,0); od=np.argsort(si,kind='stable'); st=np.flatnonzero(np.r_[True,np.diff(si[od])>0]); us=si[od][st]; ce=np.flatnonzero(va>0); cy,cx=np.divmod(ce,nx)
        cb_=np.floor((ox+(cx+.5)*c)/2).astype(int)*100003+np.floor((oy-(cy+.5)*c)/2).astype(int); ub=np.unique(np.r_[pb,cb_]); pi=np.searchsorted(ub,pb); cb=np.searchsorted(ub,cb_); nb=len(ub); bv=np.bincount(cb,va[ce],nb); okb=np.flatnonzero(bv>.5*np.median(bv[bv>0]))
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
            bn=np.bincount(pi[has],minlength=nb).astype(float); CA={}
            for n in NETS:
                def cand(nm):   # escapes per block and sprayed area for 71 cutoffs of one score
                    s=np.where(va>0,sc[n,nm],-1.); v=np.sort(s[ce])[::-1]; t=np.unique(v[np.minimum((Q_*(len(v)-1)).astype(int),len(v)-1)])[::-1]
                    crs=[crit(*x,s,Np)[has] for x in G]; crs=[np.where(z_<0,v[-1],z_) for z_ in crs]
                    BE=np.stack([np.mean([np.bincount(pi[has],z_<t_,nb) for z_ in crs],0) for t_ in t]); AB=np.stack([np.bincount(cb,va[ce]*(s[ce]>=t_),nb) for t_ in t]); return BE,AB
                C1={nm:cand(nm) for nm in [f'seg_margin{b}' for b in MG]+['seg_mean']+[f'own_margin{b}' for b in MG]+['own_mean',f'count_blur{sig}' if sig else 'count']}
                RU={'new map':[f'count_blur{sig}' if sig else 'count'],'normal net, no margin':['seg_margin0.0'],'normal net, best margin':[f'seg_margin{b}' for b in MG]+['seg_mean'],'new net weeds, best margin':[f'own_margin{b}' for b in MG]+['own_mean'],'normal net, 10 cm margin':['seg_margin0.1']}
                RU={k:tuple(np.concatenate([C1[x][i] for x in v]) for i in (0,1)) for k,v in RU.items()}
                for K in KS_:
                    if len(okb)<2*K: continue
                    for sp in range(NSPL):
                        p=np.random.default_rng(sp).permutation(okb)[:K]; ev=np.ones(nb,bool); ev[p]=False; tn=bn[p].sum()
                        if tn<10 or bn[ev].sum()<10: continue
                        for rn,(BE,AB) in RU.items():
                            es=BE[:,p]; rt=es.sum(1)/tn; dv=es-rt[:,None]*bn[p][None]; se=np.sqrt(K/(K-1)*(dv**2).sum(1))/tn; up=rt+1.28*se+.5/tn; pa=AB[:,p].sum(1); ok_=np.flatnonzero(up<=.05)
                            if len(ok_): i=ok_[np.argmin(pa[ok_])]; allr.append((n,m,sig,K,rn,BE[i][ev].sum()/bn[ev].sum(),AB[i][ev].sum()/bv[ev].sum(),0))
                            else: allr.append((n,m,sig,K,rn,0.,1.,1))
    print(m,round(time.time()-t0),'s',flush=True)
R=pd.DataFrame(allr,columns=['net','map','sigma','K','rule','esc','area','all']); R['safe']=R.esc<=.05
P=R.groupby(['net','map','sigma','K','rule'])[['esc','safe','area','all']].mean().reset_index(); P.to_csv(OUT+'/cutoff_maps.csv',index=False)
print('\nMean over maps and networks, %'); print((P.groupby(['sigma','K','rule'])[['safe','esc','area','all']].mean()*100).round(1).to_string())
print('\nPer network, K=10, %'); print((P[P.K==KS_[1]].groupby(['sigma','net','rule'])[['safe','esc','area','all']].mean()*100).round(1).to_string())
print('\nPer map, K=10, no position error, %'); q=P[(P.K==KS_[1])&(P.sigma==0)]; print((q.pivot_table(index='map',columns='rule',values='safe')*100).round(0).to_string()); print((q.pivot_table(index='map',columns='rule',values='area')*100).round(1).to_string())
print('\nRULE: relative change of sprayed area, new map vs each, mean over maps')
for (sg_,K,n),d in P.groupby(['sigma','K','net']):
    a=d.pivot(index='map',columns='rule',values='area'); f=d.pivot(index='map',columns='rule',values='safe'); print(sg_,K,n,{c:(round(float((a['new map']/a[c]-1).mean()*100),1),'safe diff',round(float((f['new map']-f[c]).mean()*100),1)) for c in a.columns if c!='new map'})
print('total',round(time.time()-t0),'s')
