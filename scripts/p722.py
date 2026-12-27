# p7-22: YOLO-type detector as a further comparison on PhenoBench. Three sizes of YOLO11-seg, fixed settings, no tuning, last weights, test tiles never used in training. Sprayed area at 5% escapes with the best margin and confidence per date, from masks or boxes. Descriptive, no target.
import os, sys, glob, time, subprocess, json, numpy as np, pandas as pd, cv2, warnings
warnings.filterwarnings('ignore'); t0=time.time(); E=os.environ.get; I='/kaggle/input/**/'; OUT=E('P7_OUT','/kaggle/working'); TMP=E('P7_TMP','/kaggle/tmp'); os.makedirs(TMP,exist_ok=True); PREP='-'
subprocess.run([sys.executable,'-m','pip','-q','install','ultralytics'],check=False)
PB=E('P7_PBP') or os.path.dirname(glob.glob(I+'pb/pb_*_te.npz',recursive=True)[0]); PPB=E('P7_PF') or os.path.dirname(glob.glob(I+'pred_mnv3_count_pb_pb_*.npz',recursive=True)[0]); NETS=E('P7_NETS','mnv3,r50,mitb2').split(','); YN=E('P7_YN','yolo11s,yolo11m,yolo11l').split(','); EP=int(E('P7_EP',100)); IS=int(E('P7_IS',576)); BS=int(E('P7_BS',32))
B_,T_=64,286; C_=T_+2*B_; Y=TMP+'/y'; [os.makedirs(f'{Y}/{k}/train',exist_ok=True) for k in ('images','labels')]; ni=nw=0
from ultralytics.data.converter import merge_multi_segment
for p in sorted(glob.glob(PB+'/pb_*_tr.npz')):
    z=np.load(p); im,pid,val=z['im'],z['pid'],z['valid']
    for r in range(im.shape[0]//C_):
        for q in range(im.shape[1]//C_):
            s=np.s_[r*C_+B_:r*C_+B_+T_,q*C_+B_:q*C_+B_+T_]
            if not val[s].any(): continue
            P=pid[s]; L=[]
            for u in np.unique(P[P>0]):
                M=cv2.resize((P==u).astype('uint8'),None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST); cs=[c for c in cv2.findContours(M,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0] if len(c)>=3]
                if not cs: continue
                g=cs[0].reshape(-1,2) if len(cs)==1 else np.concatenate(merge_multi_segment([c.reshape(-1).tolist() for c in cs]),0); L.append('0 '+' '.join(f'{v:.5f}' for v in (g/(4*T_)).clip(0,1).reshape(-1)))
            n=f"{os.path.basename(p)[:-4]}_{r}_{q}"; cv2.imwrite(f'{Y}/images/train/{n}.png',cv2.resize(im[s],(IS,IS),interpolation=cv2.INTER_LINEAR)[:,:,::-1]); open(f'{Y}/labels/train/{n}.txt','w').write('\n'.join(L)); ni+=1; nw+=len(L)
print('training tiles',ni,'weeds',nw,round(time.time()-t0),'s',flush=True)
open(TMP+'/d.yaml','w').write(f'path: {Y}\ntrain: images/train\nval: images/train\nnames:\n  0: weed\n')
open(OUT+'/ytrain.py','w').write("""import sys
from ultralytics import YOLO
n,ep,isz,bs,d,out,dev=sys.argv[1:]
YOLO(n+'-seg.pt').train(data=d,epochs=int(ep),imgsz=int(isz),batch=int(bs),project=out,name=n,exist_ok=True,seed=0,val=False,plots=False,workers=2,device=dev if dev=='cpu' else 0,verbose=False,mask_ratio=2,flipud=.5,degrees=180.)
""")
import torch; GP=['0','1'][:max(torch.cuda.device_count(),1)] if torch.cuda.is_available() else ['cpu']; jobs=sorted(YN,key=lambda n:'slm'.find(n[-1])*-1 if n[-1] in 'slm' else 0); jobs=[n for n in ('yolo11l','yolo11m','yolo11s') if n in YN] or list(YN); run_={}
while jobs or run_:
    for g in GP:
        if g in run_ and run_[g][0].poll() is not None: print(run_[g][1],'code',run_[g][0].returncode,round(time.time()-t0),'s',flush=True); del run_[g]
        if g not in run_ and jobs:
            n=jobs.pop(0); run_[g]=(subprocess.Popen([sys.executable,OUT+'/ytrain.py',n,str(EP),str(IS),str(BS),TMP+'/d.yaml',TMP+'/runs',g],stdout=open(f'{OUT}/log_{n}.txt','w'),stderr=subprocess.STDOUT,env=dict(os.environ,**({} if g=='cpu' else {'CUDA_VISIBLE_DEVICES':g}))),n)
    time.sleep(3)
for n in YN: print(n,open(f'{OUT}/log_{n}.txt').read()[-300:].replace('\r',' ')[-300:])
from ultralytics import YOLO
MP={}
for n in YN:
    net=YOLO(glob.glob(f'{TMP}/runs/**/{n}/weights/last.pt',recursive=True)[0])
    for p in sorted(glob.glob(PB+'/pb_*_te.npz')):
        m=os.path.basename(p)[:-4]; z=np.load(p); im,val=z['im'],z['valid']; A=np.zeros(val.shape,'float32'); Bx=np.zeros(val.shape,'float32'); S=[(r,q) for r in range(im.shape[0]//C_) for q in range(im.shape[1]//C_) if val[r*C_+B_+5,q*C_+B_+5]]
        for k in range(0,len(S),16):
            X=[cv2.resize(im[r*C_+B_:r*C_+B_+T_,q*C_+B_:q*C_+B_+T_],(IS,IS),interpolation=cv2.INTER_LINEAR)[:,:,::-1].copy() for r,q in S[k:k+16]]
            for (r,q),o in zip(S[k:k+16],net.predict(X,imgsz=IS,conf=.001,iou=.7,max_det=300,retina_masks=True,verbose=False)):
                a=np.zeros((T_,T_),'float32'); b=a.copy()
                if o.masks is not None:
                    cf=o.boxes.conf.cpu().numpy(); bb=o.boxes.xyxy.cpu().numpy()*T_/IS; mk=o.masks.data.cpu().numpy().astype('uint8')
                    for i_ in np.argsort(cf):
                        x0,y0,x1,y1=bb[i_]; b[int(np.floor(y0)):int(np.ceil(y1)),int(np.floor(x0)):int(np.ceil(x1))]=cf[i_]; h_=cv2.resize(mk[i_],(T_,T_),interpolation=cv2.INTER_AREA)>0; a[h_]=cf[i_]
                A[r*C_+B_:r*C_+B_+T_,q*C_+B_:q*C_+B_+T_]=a; Bx[r*C_+B_:r*C_+B_+T_,q*C_+B_:q*C_+B_+T_]=b
        MP[n,m]=(A,Bx); tp=z['pid']*val; u=np.unique(tp[tp>0]); f=lambda th:np.mean(np.bincount(tp[tp>0],(A[tp>0]>=th),u.max()+1)[u]/np.bincount(tp[tp>0],minlength=u.max()+1)[u]>=.25); print(n,m,'weeds found (25% of pixels) at confidence .5 .25 .05 .001',[round(float(f(t)),2) for t in (.5,.25,.05,.001)],round(time.time()-t0),'s',flush=True)
np.savez_compressed(OUT+'/yolo_maps.npz',**{f'{n}|{m}|{k}':(v[i]*255).round().astype('uint8') for (n,m),v in MP.items() for i,k in enumerate(('mask','box'))})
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

dn={}
for p in sorted(glob.glob(PB+'/pb_*_te.npz')):
    m=os.path.basename(p)[:-4]; z=np.load(p); sg_=avg([np.load(f'{PPB}/pred_{n}_seg_pb_{m}.npz')['weed']/255. for n in NETS]); dn=avg([dd(np.load(f'{PPB}/pred_{n}_count_pb_{m}.npz')['dens']) for n in NETS]); RR=np.random.default_rng(7); run('pb',m,z,sg_,sg_,dn,z['valid'],286,10,names=[])
    for n in ['ens']+YN:
        for i,k in enumerate(('mask','box')): d_=avg([MP[x,m][i] for x in (YN if n=='ens' else [n])]); RR=np.random.default_rng(7); run(f'{n}_{k}',m,z,d_,d_,dn,z['valid'],286,10,names=[])
SI=[f'margin{b}' for b in MG]+['mean']; MS=list(dict.fromkeys(a[1] for a in RES)); q=lambda d:'%+.1f (%+.1f to %+.1f)'%(d[0],np.percentile(d[1:],2.5),np.percentile(d[1:],97.5))
for FR in (.5,1.):
    for n in ['ens']+YN:
        K=[(f'{n}_{k}',r) for k in ('mask','box') for r in SI]; be=lambda m:np.min([RES[k,m,FR,r] for k,r in K],0); sb=lambda m:np.min([RES['pb',m,FR,r] for r in SI],0)
        print('DETECTOR',n,'part',FR,'area %',[round(float(be(m)[0])*100,1) for m in MS],'best',[min(K,key=lambda a:RES[a[0],m,FR,a[1]][0]) for m in MS],'| expected weeds against detector',q(np.mean([RES['pb',m,FR,'count0.0']/be(m)-1 for m in MS],0)*100),'| normal segmentation against detector',q(np.mean([sb(m)/be(m)-1 for m in MS],0)*100))
print('total',round(time.time()-t0),'s')
