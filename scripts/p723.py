# p7-23: all training routes with the same rules on PhenoBench: normal segmentation, plant-weighted segmentation, expected weeds, YOLO11-seg; exact position and 2 cm error, half or all of a weed, every route also with a blurred map. Descriptive, no target, no training. docs/Paper7_Plan_v4_fixes.md
import os, sys, glob, time, json, numpy as np, cv2, warnings
warnings.filterwarnings('ignore'); t0=time.time(); E=os.environ.get; I='/kaggle/input/**/'; OUT=E('P7_OUT','/kaggle/working'); PREP='-'; NETS=E('P7_NETS','mnv3,r50,mitb2').split(',')
PB=E('P7_PBP') or os.path.dirname(glob.glob(I+'pb/pb_*_te.npz',recursive=True)[0]); PF=E('P7_PF') or os.path.dirname(glob.glob(I+'pred_mnv3_count_pb_pb_*.npz',recursive=True)[0]); PW=E('P7_PW') or os.path.dirname(glob.glob(I+'pred_mnv3_wseg_pb_*.npz',recursive=True)[0]); YM=np.load(E('P7_YM') or glob.glob(I+'yolo_maps.npz',recursive=True)[0]); YN=sorted({k.split('|')[0] for k in YM.files}); print(PB,PF,PW,YN)
G=.0035; S=2; sg=G*S; c=.1; MG=(0.,.05,.1,.15,.2,.3); SIG=(0.,.02); NSH=4; NSPL=int(E('P7_SPL',200)); Q_=np.r_[0,np.geomspace(.002,1,90)]; KP=json.loads(E('P7_K','{"cw":10,"wg":8,"pb":40}'))
def fixv(m,v):
    if m!='train_test_220601_beets': return v
    w=np.load(PREP+'/train_test_220516_beets.npz')['valid']; o=np.zeros_like(v); h=min(v.shape[0],w.shape[0]); k=min(v.shape[1],w.shape[1]); o[:h,:k]=w[:h,:k]; return v&o
def blk(a,f):
    h,w=a.shape[0]//S*S,a.shape[1]//S*S; return f(f(a[:h,:w].reshape(h//S,S,w//S,S),3),1)
def crit(J,C,w,s,N,FR=.5):
    o=np.lexsort((-s[C],J)); j,v,p=J[o],s[C[o]],w[o]; cs=np.cumsum(p); st=np.r_[0,np.flatnonzero(np.diff(j))+1]; base=np.r_[0,cs[st[1:]-1]]; run=cs-np.repeat(base,np.diff(np.r_[st,len(j)])); idx=np.flatnonzero(run>=FR-1e-9)
    out=np.full(N,-np.inf); jj,f=np.unique(j[idx],return_index=True); out[jj]=v[idx[f]]; return out
def hind(cr,s,wa,a=.05):   # cutoff and area at 5% escapes, weeds known
    o=np.sort(cr); t=o[min(int(np.ceil(a*len(o)+1e-9))-0,len(o)-1)] if False else o[min(np.searchsorted(np.cumsum(np.ones(len(o))),a*len(o)+1e-9),len(o)-1)]; return t,wa[s>=t].sum()/wa.sum()
dd=lambda d:np.where(d>0,np.exp(d/10.)*1e-9,0).astype('float32')


RR=np.random.default_rng(7); NB=int(E('P7_NB',500)); OR_=[.25,.5,1,2,4,8,16,32]; TAU=[.05,.1,.2,.3,.5]; CAND=[f'or{k}' for k in OR_]+[f'orm{k}' for k in OR_]+[f'comp{t}' for t in TAU]+[f'compp{t}' for t in TAU]+['ratio']; RES={}
def own(D,wn,w):   # candidates on the 7 mm grid; D expected weeds per pixel block, wn weed probability of the same networks
    S_={}; mx=blk(wn,np.max); sm=blk(wn,np.mean)
    for t in TAU:
        n,L,_,_=cv2.connectedComponentsWithStats((mx>=t).astype('uint8'),connectivity=8); q=np.bincount(L.ravel(),D.ravel(),n); q[0]=0; S_[f'comp{t}']=np.minimum(q,1)[L].astype('float32'); S_[f'compp{t}']=np.sqrt(S_[f'comp{t}']*mx)
    r=int(round(.05/sg)); k=(2*r+1,2*r+1); S_['ratio']=(D*(cv2.blur(sm,k)+1e-4)/(cv2.blur(D,k)+1e-6)).astype('float32'); return mx,S_
def run(ds,m,z,w,wn,dens,val,T,Q,c=.1,names=CAND):
    Q=Q and int(round(Q*.1/c))   # T None: one large map with 2 m blocks; else tiles of T px with border B
    pid=z['pid']*val; H,W=val.shape; yy,xx=np.nonzero(pid); u0,J=np.unique(pid[yy,xx],return_inverse=True); Np=len(u0); tot=np.bincount(J).astype(float); f0=np.zeros(Np,int); f0[J[::-1]]=np.arange(len(J))[::-1]
    V=blk(val.astype('float32'),np.mean); vh,vw=V.shape; w=cv2.blur(w,(3,3))*val; wm=blk(w,np.max); wa_=blk(w,np.mean); D=blk(dens*val,np.sum); SM={}; 
    for b in MG:
        r=int(round(b/sg)); SM[f'margin{b}']=('max',wm if r==0 else cv2.dilate(wm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))))
    SM['mean']=('sum',wa_); SM['count0.0']=('sum',D); pass
    if T is None:
        nx=int(W*G/c)+1; ny=int(H*G/c)+1; N=nx*ny; ox,oy=z['origin']; yc=(np.arange(vh)+.5)*sg; xc=(np.arange(vw)+.5)*sg; si=(np.minimum((yc/c).astype(int),ny-1)[:,None]*nx+np.minimum((xc/c).astype(int),nx-1)[None]).ravel()
        def cell(dy,dx): return np.clip(np.floor(((yy+.5)*G+dy)/c).astype(int),0,ny-1).astype(np.int64)*nx+np.clip(np.floor(((xx+.5)*G+dx)/c).astype(int),0,nx-1)
        q=A[A['map']==m].set_index('pid').reindex(u0); pb=np.floor(q.x.values/2).astype(int)*100003+np.floor(q.y.values/2).astype(int)
    else:
        B=64; C=T+2*B; nty,ntx=H//C,W//C; nx=ntx*Q; ny=nty*Q; N=nx*ny+1
        def c2(y,x,dy=0.,dx=0.):
            ty,tx=np.minimum(y//C,nty-1).astype(int),np.minimum(x//C,ntx-1).astype(int); ly,lx=(y-ty*C-B)*G+dy,(x-tx*C-B)*G+dx; return ty*Q+np.clip(np.floor(ly/c).astype(int),0,Q-1),tx*Q+np.clip(np.floor(lx/c).astype(int),0,Q-1)
        yc=(np.arange(vh)+.5)*S; xc=(np.arange(vw)+.5)*S; sy=c2(yc,np.zeros(vh))[0]; sx=c2(np.zeros(vw),xc)[1]; iny=((yc%C)>=B)&((yc%C)<B+T); inx=((xc%C)>=B)&((xc%C)<B+T); si=np.where(iny[:,None]&inx[None],sy[:,None]*nx+sx[None],N-1).ravel()
        def cell(dy,dx): a,b=c2(yy+.5,xx+.5,dy,dx); return a.astype(np.int64)*nx+b
        pb=(yy[f0]//C).astype(int)*1000+(xx[f0]//C).astype(int)
    cnt=np.bincount(si,minlength=N).astype(float); va=np.bincount(si,V.ravel(),N)/np.maximum(cnt,1)
    if T is not None: va[-1]=0
    va=np.where(va>=.5,va,0); od=np.argsort(si,kind='stable'); st=np.flatnonzero(np.r_[True,np.diff(si[od])>0]); us=si[od][st]; ce=np.flatnonzero(va>0); cy,cx=np.divmod(ce,nx)
    cb_=np.floor((ox+(cx+.5)*c)/2).astype(int)*100003+np.floor((oy-(cy+.5)*c)/2).astype(int) if T is None else (cy//Q)*1000+cx//Q
    ub=np.unique(np.r_[pb,cb_]); pi=np.searchsorted(ub,pb); cb=np.searchsorted(ub,cb_); nb=len(ub); bv=np.bincount(cb,va[ce],nb); okb=np.flatnonzero(bv>.5*np.median(bv[bv>0])); sc={}
    for k,(how,a) in SM.items():
        if how=='max': v=np.zeros(N); v[us]=np.maximum.reduceat(a.ravel()[od],st)
        else: v=np.bincount(si,a.ravel(),N)/np.maximum(cnt,1)
        sc[k]=np.where(va>0,v,-1.)
    simple=[f'margin{b}' for b in MG]+['mean']; bl=lambda a,sd:cv2.GaussianBlur(a,(0,0),sd/sg)
    for k,(how,a) in {'meanblur':('sum',bl(wa_,.02)),'maxblur':('max',bl(wm,.02)),'cnt':('sum',D),'cntblur':('sum',bl(D,.02))}.items():
        if how=='max': v=np.zeros(N); v[us]=np.maximum.reduceat(a.ravel()[od],st)
        else: v=np.bincount(si,a.ravel(),N)/np.maximum(cnt,1)
        sc[k]=np.where(va>0,v,-1.)
    bt=np.vstack([np.ones(nb),np.array([np.bincount(RR.choice(okb,len(okb)),minlength=nb) for _ in range(NB)])]).astype('float32')
    for SDV in (0.,.02):
        sh=np.zeros((1,2)) if SDV==0 else np.random.default_rng(3).normal(0,SDV,(8,2)); sh=sh if SDV==0 else np.r_[sh,-sh]; GG=[]
        for dx,dy in sh: u,i_=np.unique(J.astype(np.int64)*N+cell(dy,dx),return_inverse=True); GG.append((u//N,u%N,np.bincount(i_)/tot[u//N]))
        W0=np.tile(pi,len(GG))
        for FR in (.5,1.):
            for k in (['cnt','cntblur'] if ds=='count' else simple+['meanblur','maxblur']):
                x=np.concatenate([crit(*g,sc[k],Np,FR) for g in GG]); x=np.where(x<0,sc[k][ce].min(),x); v=sc[k][ce]; o=np.argsort(x,kind='stable'); xs=x[o]; q=np.argsort(-v,kind='stable'); vs=-v[q]; A_=va[ce][q]; wo=W0[o]; a=[]
                for b in range(len(bt)): cw=np.cumsum(bt[b][wo]); g=int((cw<=.05*cw[-1]+1e-6).sum()); t=xs[min(g,len(xs)-1)]; y=A_*bt[b][cb[q]]; a.append(y[:np.searchsorted(vs,-t,'right')].sum()/y.sum())
                RES[ds,m,SDV,FR,k]=np.array(a,'float32')
    print(ds,m,round(time.time()-t0),'s',flush=True)
avg=lambda L:np.mean(L,0).astype('float32')
for p in sorted(glob.glob(PB+'/pb_*_te.npz')):
    m=os.path.basename(p)[:-4]; z=np.load(p); z0=np.zeros(z['valid'].shape,'float32'); pr=lambda P,h,k:[np.load(f'{P}/pred_{n}_{h}_pb_{m}.npz')[k] for n in NETS]
    for ds,w,d in (('seg',avg([x/255. for x in pr(PF,'seg','weed')]),z0),('wseg',avg([x/255. for x in pr(PW,'wseg','weed')]),z0),('count',z0,avg([dd(x) for x in pr(PF,'count','dens')])),('yolo',avg([YM[f'{n}|{m}|mask']/255. for n in YN]),z0)): RR=np.random.default_rng(7); run(ds,m,z,w,w,d,z['valid'],286,10)
MS=list(dict.fromkeys(a[1] for a in RES)); SI=[f'margin{b}' for b in MG]+['mean']; q=lambda d:'%+.1f (%+.1f to %+.1f)'%(d[0],np.percentile(d[1:],2.5),np.percentile(d[1:],97.5))
def best(ds,m,sd,fr,bl): K=(['cnt'] if sd==0 or not bl else ['cntblur']) if ds=='count' else SI+(['meanblur','maxblur'] if bl else []); return np.min([RES[ds,m,sd,fr,k] for k in K],0),min(K,key=lambda k:RES[ds,m,sd,fr,k][0])
for sd in (0.,.02):
    for fr in (.5,1.):
        for bl in ((0,) if sd==0 else (0,1)):
            print(f'== position error {sd} part {fr} blurred maps allowed {bl}')
            for ds in ('seg','wseg','count','yolo'): print('AREA',ds,[round(float(best(ds,m,sd,fr,bl)[0][0])*100,1) for m in MS],[best(ds,m,sd,fr,bl)[1] for m in MS],'| against normal seg',q(np.mean([best(ds,m,sd,fr,bl)[0]/best('seg',m,sd,fr,bl)[0]-1 for m in MS],0)*100),'| against yolo',q(np.mean([best(ds,m,sd,fr,bl)[0]/best('yolo',m,sd,fr,bl)[0]-1 for m in MS],0)*100),'| count against this',q(np.mean([best('count',m,sd,fr,bl)[0]/best(ds,m,sd,fr,bl)[0]-1 for m in MS],0)*100))
np.savez_compressed(OUT+'/routes.npz',**{'|'.join(map(str,k)):v for k,v in RES.items()}); print('total',round(time.time()-t0),'s')
