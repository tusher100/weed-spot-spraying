# p7-21: a spray score for products that must cover the whole weed. No training. Candidates are compared on CognitiveWeeding and WeedsGalore only; the script freezes the best one and then tests it ONCE on PhenoBench. Rule: docs/Paper7_Plan_v3.md
import os, sys, glob, time, zipfile, json, base64, zlib, io, numpy as np, pandas as pd, warnings, cv2
warnings.filterwarnings('ignore'); t0=time.time(); OUT=os.environ.get('P7_OUT3','/kaggle/working'); TMP=os.environ.get('P7_TMP','/kaggle/tmp'); os.makedirs(TMP,exist_ok=True); pd.set_option('display.width',250)
E=os.environ.get; I='/kaggle/input/**/'; al=glob.glob(I+'plants_pred.csv',recursive=True)
P0=E('P7_PRED') or [os.path.dirname(p) for p in al if 'p7-02' in p][0]; P1=E('P7_PRED1') or [os.path.dirname(p) for p in al if 'p7-07' in p][0]
PREP=E('P7_PREP') or os.path.dirname(glob.glob(I+'prep/plants.csv',recursive=True)[0]); ZP=E('P7_WG') or glob.glob(I+'weedsgalore.zip',recursive=True)[0]
PWG=E('P7_PD') or os.path.dirname(glob.glob(I+'pred_mnv3_count_wg_wg_*.npz',recursive=True)[0]); PB=E('P7_PBP') or os.path.dirname(glob.glob(I+'pb/pb_*_te.npz',recursive=True)[0]); PPB=E('P7_PF') or os.path.dirname(glob.glob(I+'pred_mnv3_count_pb_pb_*.npz',recursive=True)[0])
NETS=E('P7_NETS','mnv3,r50,mitb2').split(','); print(P0,P1,PREP,PWG,PB,PPB,NETS,flush=True)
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
    V=blk(val.astype('float32'),np.mean); vh,vw=V.shape; w=cv2.blur(w,(3,3))*val; wm=blk(w,np.max); wa_=blk(w,np.mean); D=blk(dens*val,np.sum); SM={}; wn=cv2.blur(wn,(3,3))*val; mx,S_=own(D,wn,w)
    for b in MG:
        r=int(round(b/sg)); SM[f'margin{b}']=('max',wm if r==0 else cv2.dilate(wm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))))
    SM['mean']=('sum',wa_); SM['count0.0']=('sum',D); SM['own0']=('max',mx); SM['ownmean']=('sum',blk(wn,np.mean)); SM.update({k:('max',a) for k,a in S_.items()})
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
    num=np.where(va>0,np.bincount(si,D.ravel(),N),-1.)   # expected weeds per cell
    for k in OR_:
        sc[f'or{k}']=np.where(va>0,np.maximum(np.clip(num,0,1)*k,sc['own0']),-1.); sc[f'orm{k}']=np.where(va>0,np.maximum(np.clip(num,0,1)*k,sc['ownmean']),-1.)
    for t in TAU: sc[f'comp{t}']=np.where(va>0,np.maximum(np.clip(num,0,1),sc[f'comp{t}']),-1.)
    u,i_=np.unique(J.astype(np.int64)*N+cell(0.,0.),return_inverse=True); g0=(u//N,u%N,np.bincount(i_)/tot[u//N]); simple=[f'margin{b}' for b in MG]+['mean']; osim=['own0','ownmean']; wt=va[ce].sum()
    sc['perfect']=np.where(va>0,np.bincount(g0[1],g0[2],N),-1.); pa=np.where(va>0,np.bincount(g0[1],np.ones(len(g0[1])),N),-1.); sc['perfect1']=np.minimum(pa,1)
    bt=np.vstack([np.ones(nb),np.array([np.bincount(RR.choice(okb,len(okb)),minlength=nb) for _ in range(NB)])]).astype('float32')
    for FR in (.5,1.):
        for k in simple+osim+['count0.0']+list(names)+['perfect1' if FR==1 else 'perfect']:
            x=crit(*g0,sc[k],Np,FR); x=np.where(x<0,sc[k][ce].min(),x); v=sc[k][ce]; o=np.argsort(x,kind='stable'); xs=x[o]; q=np.argsort(-v,kind='stable'); vs=-v[q]; A_=va[ce][q]; W=bt[:,pi][:,o]; cw=np.cumsum(W,1); g=(cw<=.05*cw[:,-1:]+1e-6).sum(1); t=xs[np.minimum(g,len(xs)-1)]; n_=np.searchsorted(vs,-t,'right')
            a=[]
            for b in range(len(bt)): y=A_*bt[b][cb[q]]; a.append(y[:n_[b]].sum()/y.sum())
            RES[ds,m,FR,'full' if k.startswith('perfect') else k]=np.array(a,'float32')
    b_=lambda FR,K:min(RES[ds,m,FR,k][0] for k in K); print(ds,m,'weeds',Np,*[f"| part {FR}: simple {b_(FR,simple)*100:.1f} own simple {b_(FR,osim)*100:.1f} count {RES[ds,m,FR,'count0.0'][0]*100:.1f} perfect {RES[ds,m,FR,'full'][0]*100:.1f}" for FR in (.5,1.)],round(time.time()-t0),'s',flush=True)
def cmp(ds,k,FR,base='simple'):
    M=[x for x in dict.fromkeys(a[1] for a in RES if a[0]==ds)]
    if ds=='wg': M=[x for x in M if '06-15' not in x]
    B=[f'margin{b}' for b in MG]+['mean'] if base=='simple' else ['own0','ownmean']; d=np.mean([RES[ds,m,FR,k]/np.min([RES[ds,m,FR,b] for b in B],0)-1 for m in M],0)*100; return d[0],np.percentile(d[1:],2.5),np.percentile(d[1:],97.5)
avg=lambda L:np.mean(L,0).astype('float32')
D=TMP+'/wg'; zipfile.ZipFile(ZP).extractall(D); SA=json.load(open(D+'/samples.json'))['samples']; T=int(round(600*.0025/G)); C=T+128; grp={}
for x in SA:
    if 'train' not in x['tags']: grp.setdefault(x['date'],[]).append(x)
for d,L in sorted(grp.items()):   # same tile order as in p7-11 to p7-14
    L=sorted(L,key=lambda x:x['filepath']); nc=4; nr=-(-len(L)//nc); val=np.zeros((nr*C,nc*C),bool); pid=np.zeros((nr*C,nc*C),'int32'); k=0; IM=np.zeros((nr*C,nc*C,3),'uint8'); LB=np.full((nr*C,nc*C),255,'uint8')
    for i,x in enumerate(L):
        sm=cv2.imread(D+'/'+x['ground_truth_semantic']['mask_path'],-1); sm=sm if sm.ndim==2 else sm[...,0]; ins=np.zeros((600,600),'int32')
        for q in x['ground_truth']['detections']:
            if q['label']=='maize': continue
            M=np.load(io.BytesIO(zlib.decompress(base64.b64decode(q['mask']['$binary']['base64']))),allow_pickle=False)>0; bx=q['bounding_box']; x0,y0=int(round(bx[0]*600)),int(round(bx[1]*600)); h=min(M.shape[0],600-y0); w=min(M.shape[1],600-x0); k+=1; ins[y0:y0+h,x0:x0+w][M[:h,:w]]=k
        ix=np.minimum(((np.arange(T)+.5)*600/T).astype(int),599); p=ins[ix][:,ix]; l=sm[ix][:,ix]; l=np.where(l==1,1,np.where(l>1,2,0)); l=np.where((p>0)&(l==0),2,l); p=np.where(l==2,p,0); r_,c_=divmod(i,nc); s_=np.s_[r_*C+64:r_*C+64+T,c_*C+64:c_*C+64+T]; val[s_]=True; pid[s_]=p
    m=f'wg_{d}_te'; run('wg',m,dict(pid=pid),avg([np.load(f'{PWG}/pred_{n}_seg_wg_{m}.npz')['weed']/255. for n in NETS]),avg([np.load(f'{PWG}/pred_{n}_count_wg_{m}.npz')['weed']/255. for n in NETS]),avg([dd(np.load(f'{PWG}/pred_{n}_count_wg_{m}.npz')['dens']) for n in NETS]),val,T,15)
A=pd.read_csv(P0+'/plants_pred.csv')
for m in dict.fromkeys(A['map']):
    z=np.load(f'{PREP}/{m}.npz'); val=fixv(m,z['valid']); pid=z['pid'].copy(); pid[~np.isin(pid,A[A['map']==m].pid.values)]=0; L=[]; WN=[]; assert glob.glob(f'{P1}/pred_{NETS[0]}_f*_{m}.npz') or E('P7_MK')
    for n in NETS:
        d=0; w2=0
        for f in glob.glob(f'{P1}/pred_{n}_f*_{m}.npz'): r_=np.load(f); d=np.maximum(d,r_['dens']); w2=np.maximum(w2,r_['weed'])
        L.append(dd(d)); WN.append(w2/255.)
    run('cw',m,dict(pid=pid,origin=z['origin']),avg([np.load(f'{P0}/weed_{n}_{m}.npz')['weed']/255. for n in NETS]),avg(WN),avg(L),val,None,None)
T_=pd.DataFrame([dict(score=k,cw=cmp('cw',k,1.)[0],wg=cmp('wg',k,1.)[0],cw_half=cmp('cw',k,.5)[0],wg_half=cmp('wg',k,.5)[0]) for k in ['count0.0','own0','ownmean']+CAND]); T_['dev']=(T_.cw+T_.wg)/2; print(T_.round(1).to_string(index=False))
pick=T_[T_.score.isin(CAND)].sort_values('dev').score.iloc[0]; print('PICKED on development data:',pick,'(change in area, whole weed, against best simple rule)'); [print('DEV',ds,pick,'part',FR,'against',b,'%+.1f (%+.1f to %+.1f)'%cmp(ds,pick,FR,b)) for ds in ('cw','wg') for FR in (1.,.5) for b in ('simple','own')]
print('--- PhenoBench, one test',flush=True)
for p in sorted(glob.glob(PB+'/pb_*_te.npz')):
    m=os.path.basename(p)[:-4]; z=np.load(p); C_=[np.load(f'{PPB}/pred_{n}_count_pb_{m}.npz') for n in NETS]; run('pb',m,z,avg([np.load(f'{PPB}/pred_{n}_seg_pb_{m}.npz')['weed']/255. for n in NETS]),avg([x['weed']/255. for x in C_]),avg([dd(x['dens']) for x in C_]),z['valid'],286,10,names=[pick])
for FR in (1.,.5):
    for k in (pick,'count0.0'): [print('TEST',k,'part',FR,'against',b,'%+.1f (%+.1f to %+.1f)'%cmp('pb',k,FR,b)) for b in ('simple','own')]
    for m in dict.fromkeys(a[1] for a in RES if a[0]=='pb'): print('AREA',m,'part',FR,{k:round(float(RES['pb',m,FR,k][0])*100,1) for k in [f'margin{b}' for b in MG]+['mean','own0','ownmean','count0.0',pick,'full']})
d=cmp('pb',pick,1.); print('RULE', 'PASS' if d[2]<0 else 'FAIL',d); np.savez_compressed(OUT+'/whole.npz',**{'|'.join(map(str,k)):v for k,v in RES.items()}); print('total',round(time.time()-t0),'s')
