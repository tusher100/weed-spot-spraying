# p7-16: CONFIRMATION of method version 2 on PhenoBench. Method and pass rule were frozen before this run (docs/Paper7_Plan_v3.md)
import os, sys, glob, subprocess, time, textwrap, numpy as np, cv2, pandas as pd
OUT=os.environ.get('P7_OUT2','/kaggle/working'); TEST=os.environ.get('P7_TEST'); TMP=os.environ.get('P7_TMP','/kaggle/tmp'); os.makedirs(TMP+'/old',exist_ok=True)
subprocess.run([sys.executable,'-m','pip','-q','install','segmentation-models-pytorch'],check=False)
PREP=os.environ.get('P7_PREP') or os.path.dirname(glob.glob('/kaggle/input/**/prep/plants.csv',recursive=True)[0]); WG=os.environ.get('P7_PBP') or os.path.dirname(glob.glob('/kaggle/input/**/pb/pb_*_te.npz',recursive=True)[0]); G=.0035; T=286; B=64; C=T+2*B; Q=10
print('PhenoBench maps',[os.path.basename(p) for p in sorted(glob.glob(WG+'/pb_*.npz'))])
import json, zipfile, base64, zlib, io
def old_field():
    OLD=TMP+'/old'; ZP=os.environ.get('P7_WG') or glob.glob('/kaggle/input/**/weedsgalore.zip',recursive=True)[0]
    # tiles -> 3.5 mm mosaics, one per date and role; official train split = train, official val + test = held out (nothing is tuned)
    G=.0035; D=TMP+'/wg'; zipfile.ZipFile(ZP).extractall(D); S=json.load(open(D+'/samples.json'))['samples']; G=.0035; T=int(round(600*.0025/G)); B=64; C=T+2*B
    grp={}
    for x in S: grp.setdefault((x['date'],'tr' if 'train' in x['tags'] else 'te'),[]).append(x)
    for (d,ro),L in sorted(grp.items()):
        L=sorted(L,key=lambda x:x['filepath']); nc=4; nr=-(-len(L)//nc); im=np.zeros((nr*C,nc*C,3),'uint8'); lab=np.zeros((nr*C,nc*C),'uint8'); val=np.zeros((nr*C,nc*C),bool); pid=np.zeros((nr*C,nc*C),'int32'); k=0; lost=0
        for i,x in enumerate(L):
            a=cv2.cvtColor(cv2.imread(D+'/'+x['filepath']),cv2.COLOR_BGR2RGB); sm=cv2.imread(D+'/'+x['ground_truth_semantic']['mask_path'],-1); sm=sm if sm.ndim==2 else sm[...,0]; ins=np.zeros((600,600),'int32'); k0=k
            for q in x['ground_truth']['detections']:
                if q['label']=='maize': continue
                M=np.load(io.BytesIO(zlib.decompress(base64.b64decode(q['mask']['$binary']['base64']))),allow_pickle=False)>0; bx=q['bounding_box']; x0,y0=int(round(bx[0]*600)),int(round(bx[1]*600)); h=min(M.shape[0],600-y0); w=min(M.shape[1],600-x0); k+=1; ins[y0:y0+h,x0:x0+w][M[:h,:w]]=k
            ix=np.minimum(((np.arange(T)+.5)*600/T).astype(int),599); p=ins[ix][:,ix]; l=sm[ix][:,ix]; l=np.where(l==1,1,np.where(l>1,2,0)); l=np.where((p>0)&(l==0),2,l); p=np.where(l==2,p,0); lost+=k-k0-len(np.unique(p[p>0]))
            r_,c_=divmod(i,nc); y,xx=r_*C,c_*C; im[y:y+C,xx:xx+C]=cv2.copyMakeBorder(cv2.resize(a,(T,T),interpolation=cv2.INTER_AREA),B,B,B,B,cv2.BORDER_REFLECT); s_=np.s_[y+B:y+B+T,xx+B:xx+B+T]; lab[s_]=l; val[s_]=True; pid[s_]=p
        miss=((lab==2)&(pid==0)).sum()/max(1,(lab==2).sum()); np.savez_compressed(f'{OLD}/wg_{d}_{ro}.npz',im=im,lab=lab,valid=val,pid=pid,origin=np.array([0.,0.]),g=G)
        print(d,ro,'tiles',len(L),'weeds',k,'lost at 3.5 mm',lost,'per m2',round(k/(val.sum()*G*G),1),'weed cover %',round((lab[val]==2).mean()*100,2),'weed pixels without plant id',round(miss,4),flush=True)

old_field()
open(OUT+'/train.py','w').write(textwrap.dedent('''
import sys, os, glob, time, numpy as np, pandas as pd, cv2, torch, torch.nn.functional as F, segmentation_models_pytorch as smp
cv2.setNumThreads(0)
NET,HEAD,MODE,PREP,WG,OUT,ITS,BS=sys.argv[1:7]+[int(sys.argv[7]),int(sys.argv[8])]; FOLD=0; TAG=f'{NET}_{HEAD}_{MODE}'; C=128 if ITS<10 else 256
def fixv(PREP,m,v):
    if m!='train_test_220601_beets': return v
    w=np.load(PREP+'/train_test_220516_beets.npz')['valid']; o=np.zeros_like(v); h=min(v.shape[0],w.shape[0]); k=min(v.shape[1],w.shape[1]); o[:h,:k]=w[:h,:k]; return v&o
dev='cuda' if torch.cuda.is_available() else 'cpu'
D={}; fm={}
OLD=os.environ['P7_OLD']; src=[(WG,p) for p in sorted(glob.glob(WG+'/pb_*.npz')) if MODE=='pb' or p.endswith('_te.npz')]+([(PREP,p) for p in sorted(glob.glob(PREP+'/*.npz'))+sorted(glob.glob(OLD+'/wg_*.npz'))] if MODE=='old' else [])
for R_,p in src:
    m=os.path.basename(p)[:-4]; z=np.load(p); v=fixv(PREP,m,z['valid']); pid=z['pid']*v; n=np.bincount(pid.ravel()); n[0]=1; q=1/np.maximum(n,1).astype('float32'); q[0]=0
    D[m]=dict(im=z['im'],lab=np.where(v,z['lab'],255).astype('uint8'),g=float(z['g']),q=q[pid]); fm[m]=np.full(v.shape,0 if R_==WG and m.endswith('_te') else 1,'uint8')
T={m:np.where(fm[m]==FOLD,255,d['lab']).astype('uint8') for m,d in D.items()}
wt={m:(T[m]!=255).sum() for m in D}; ms=[m for m in D if wt[m]>5000]; pr=np.array([wt[m] for m in ms],float); pr/=pr.sum()
idx={m:np.flatnonzero(T[m]!=255).astype('uint32') for m in ms}; wid={m:np.flatnonzero(T[m]==2).astype('uint32') for m in ms}
MEAN=np.array([.485,.456,.406],'float32'); STD=np.array([.229,.224,.225],'float32')
class DS(torch.utils.data.IterableDataset):
    def __iter__(s):
        r=np.random.default_rng(1000*FOLD+torch.utils.data.get_worker_info().id if torch.utils.data.get_worker_info() else FOLD)
        while True:
            m=ms[r.choice(len(ms),p=pr)]; W=T[m].shape[1]; pool=wid[m] if r.random()<.5 and len(wid[m]) else idx[m]; k=int(pool[r.integers(len(pool))]); y,x=divmod(k,W)
            y+=r.integers(-C//3,C//3+1); x+=r.integers(-C//3,C//3+1); a=r.uniform(0,2*np.pi); s_=2*r.uniform(.8,1.25); S=2*C
            M=cv2.getRotationMatrix2D((float(x),float(y)),np.degrees(a),s_); M[0,2]+=S/2-x; M[1,2]+=S/2-y
            i=cv2.warpAffine(D[m]['im'],M,(S,S),flags=cv2.INTER_LINEAR); l=cv2.warpAffine(T[m],M,(S,S),flags=cv2.INTER_NEAREST,borderValue=255); e=cv2.warpAffine(D[m]['q'],M,(S,S),flags=cv2.INTER_NEAREST)/s_**2*(l!=255)
            if r.random()<.5: i=i[:,::-1]; l=l[:,::-1]; e=e[:,::-1]
            i=i.astype('float32')/255; i=(i-i.mean())*r.uniform(.75,1.25)+i.mean()*r.uniform(.75,1.25)*r.uniform(.93,1.07,3).astype('float32'); i=np.clip(i,0,1)
            yield torch.from_numpy(((i-MEAN)/STD).astype('float32').transpose(2,0,1).copy()),torch.from_numpy(l.astype('int64').copy()),torch.from_numpy(e.astype('float32').copy())
def build():
    w=None if ITS<10 else 'imagenet'
    if NET=='mnv3': return smp.Unet('tu-mobilenetv3_large_100',encoder_weights=w,classes=4)
    if NET=='r50': return smp.Unet('resnet50',encoder_weights=w,classes=4)
    if NET=='mitb2': return smp.Segformer('mit_b2',encoder_weights=w,classes=4)
torch.manual_seed(FOLD); net=build().to(dev); opt=torch.optim.AdamW(net.parameters(),1e-9,weight_decay=.01); mx=3e-4 if NET!='mitb2' else 1e-4
sch=torch.optim.lr_scheduler.OneCycleLR(opt,mx,total_steps=ITS+2,pct_start=.1); sc=torch.amp.GradScaler(dev,enabled=dev=='cuda'); cw=torch.tensor([1.,1.,2.],device=dev)
KS=(14,57,143); np.random.seed(FOLD); it=iter(torch.utils.data.DataLoader(DS(),batch_size=BS,num_workers=2 if ITS>=10 else 0)); t0=time.time(); al=0
for k in range(ITS):
    x,y,e=next(it); e=e.to(dev); x=x.to(dev,non_blocking=True); y=y.to(dev,non_blocking=True)
    with torch.autocast(dev,dtype=torch.float16 if dev=='cuda' else torch.bfloat16):
        o=net(x)
    o=o.float(); dn=1e-4*torch.exp(o[:,3].clamp(-8,8)); o=o[:,:3]; v=(y!=255).float(); p=o.softmax(1)[:,2]*v; t=(y==2).float()
    loss=F.cross_entropy(o,y,weight=cw,ignore_index=255)+1-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1); ln=0
    for K in KS:   # Poisson loss on the number of weeds in square cells of about 2.5, 10 and 25 cm, random grid offset
        a,b=np.random.randint(0,K,2) if K<2*C//2 else (0,0); f=lambda z: F.avg_pool2d(z[:,None,a:,b:],K)*K*K
        lam,cn,vv=f(dn*v),f(e),f(v)/K/K; w_=(vv>.98).float(); ln=ln+((lam-cn*torch.log(lam+1e-6))*w_).sum()/((cn*w_).sum()+1)/len(KS)
    loss=loss+ln*(HEAD=='count')
    opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step(); al=.98*al+.02*loss.item() if k else loss.item()
    if k%1000==0 or k==ITS-1: print(TAG,k,round(al,3),round(time.time()-t0),'s',flush=True)
torch.save(net.state_dict(),f'{OUT}/{TAG}.pt'); net.eval(); hann=np.outer(np.hanning(C+2)[1:-1],np.hanning(C+2)[1:-1]).astype('float32')+1e-3
for m,d in D.items():
    te=fm[m]==FOLD
    if not (te&(d['lab']!=255)).any(): continue
    H,W=te.shape; P=np.zeros((3,H+2*C,W+2*C),'float32'); N=np.zeros((H+2*C,W+2*C),'float32'); im=np.pad(d['im'],((C,C),(C,C),(0,0)),mode='reflect' if min(H,W)>C else 'edge'); tp=np.pad(te,C)
    cs=[(y,x) for y in range(0,H+C,C//2) for x in range(0,W+C,C//2) if tp[y:y+C,x:x+C].any()]
    for j in range(0,len(cs),32):
        b=np.stack([cv2.resize(im[y:y+C,x:x+C],(2*C,2*C),interpolation=cv2.INTER_LINEAR) for y,x in cs[j:j+32]]).astype('float32')/255; b=torch.from_numpy(((b-MEAN)/STD).transpose(0,3,1,2)).to(dev)
        with torch.no_grad(),torch.autocast(dev,dtype=torch.float16 if dev=='cuda' else torch.bfloat16): o=net(b)
        o=o.float(); o=torch.cat([F.avg_pool2d(o[:,:3].softmax(1)[:,1:],2),F.avg_pool2d(1e-4*torch.exp(o[:,3:].clamp(-8,8)),2)*4],1).cpu().numpy()
        for (y,x),q in zip(cs[j:j+32],o): P[:,y:y+C,x:x+C]+=q*hann; N[y:y+C,x:x+C]+=hann
    P=(P/np.maximum(N,1e-6))[:,C:C+H,C:C+W]; np.savez_compressed(f'{OUT}/pred_{TAG}_{m}.npz',weed=np.where(te,np.round(P[1]*255),0).astype('uint8'),crop=np.where(te,np.round(P[0]*255),0).astype('uint8'),dens=np.where(te,np.round(np.clip(np.log(P[2]+1e-9)-np.log(1e-9),0,25)*10),0).astype('uint8'))
print(TAG,'finished',round(time.time()-t0),'s',flush=True)
'''))
import torch
ng=max(1,torch.cuda.device_count()); print('GPUs',torch.cuda.device_count()); ITS=int(os.environ.get('P7_ITS',4000)); BS=int(os.environ.get('P7_BS',16)); NETS=os.environ.get('P7_NETS','mnv3,r50,mitb2').split(',')
jobs=[(n,h,mo) for mo in ('pb','old') for n in NETS for h in ('seg','count')]; run={}; fail=[]; t0=time.time()
while jobs or run:
    for g in range(ng):
        if g not in run and jobs:
            j=jobs.pop(0); t='_'.join(j); L=open(f'{OUT}/log_{t}.txt','w'); run[g]=(subprocess.Popen([sys.executable,OUT+'/train.py',*j,PREP,WG,OUT,str(ITS),str(BS)],stdout=L,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),P7_OLD=TMP+'/old')),t)
    for g in list(run):
        p,t=run[g]
        if p.poll() is not None:
            tx=open(f'{OUT}/log_{t}.txt').read(); print(f'[{time.time()-t0:.0f}s] {t} exit {p.returncode}:',tx.strip().splitlines()[-1][:300],flush=True)
            if p.returncode: fail.append(t); print(tx[-1500:])
            del run[g]
    time.sleep(1 if TEST else 5)
print('failed',fail)

# ---- evaluation, same rules as p7-08; bootstrap over tiles ----
S=2; MG=(0.,.05,.1,.15,.2,.3); SIG=(0.,.02); NSH=8; LV=(.02,.05,.1); NB=int(os.environ.get('P7_NB',500)); pd.set_option('display.width',250)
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

PD=OUT; t0=time.time(); BASE=list(NETS); NETS=BASE+['ens']; rows=[]; boot={}; cal=[]; c=.1; unc=[]
for mo in ('pb','old'):
  for pth in sorted(glob.glob(WG+'/pb_*_te.npz')):
    m=os.path.basename(pth)[:-4]
    
    z=np.load(pth); g=G; val=z['valid']; pid=z['pid']*val; H,W=val.shape; yy,xx=np.nonzero(pid); u0,J=np.unique(pid[yy,xx],return_inverse=True); Np=len(u0); tot=np.bincount(J).astype(float); has=np.ones(Np,bool)
    tile=lambda y,x:(y//C).astype(int)*100+(x//C).astype(int)
    f0=np.zeros(Np,int); f0[J[::-1]]=np.arange(len(J))[::-1]; pb=tile(yy[f0],xx[f0]); V=blk(val.astype('float32'),np.mean); vh,vw=V.shape; sg=g*S; SM={}
    for n in NETS:
        for hd,tag in (('seg','seg'),('count','own')):
            q=[np.load(f'{PD}/pred_{b}_{hd}_{mo}_{m}.npz') for b in (BASE if n=='ens' else [n])]; w=cv2.blur(np.mean([x['weed'].astype('float32')/255 for x in q],0),(3,3))*val; wm=blk(w,np.max); wa=blk(w,np.mean)
            for b in MG:
                r=int(round(b/sg)); SM[n,f'{tag}_margin{b}']=('max',wm if r==0 else cv2.dilate(wm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))))
            SM[n,f'{tag}_mean']=('sum',wa); b_=w>=.5; X=(b_&(z['lab']==2)).sum()/max(1,((b_|(z['lab']==2))&val).sum()); rec=(np.bincount(J,b_[yy,xx])/tot>=.25).mean()
            if hd=='count':
                d=np.mean([np.where(x['dens']>0,np.exp(x['dens']/10.)*1e-9,0) for x in q],0).astype('float32')*val; D_=blk(d,np.sum); SM[n,'count']=('sum',D_); W0=SM[n,'seg_mean'][1]
                for s in SIG[1:]: SM[n,f'count_blur{s}']=('sum',cv2.GaussianBlur(D_,(0,0),s/sg))
            cal.append(dict(mode=mo,map=m,net=n,head=hd,weeds=Np,iou=X,found=rec,count_ratio=float(D_.sum())/Np if hd=='count' else np.nan))
    nty,ntx=H//C,W//C; nx=ntx*Q; ny=nty*Q; N=nx*ny
    def cell(y,x,dy=0.,dx=0.):   # pixel position -> cell; every tile is Q x Q full cells starting at its corner
        ty,tx=np.minimum(y//C,nty-1).astype(int),np.minimum(x//C,ntx-1).astype(int); ly,lx=(y-ty*C-B)*g+dy,(x-tx*C-B)*g+dx
        return ty*Q+np.clip(np.floor(ly/c).astype(int),0,Q-1),tx*Q+np.clip(np.floor(lx/c).astype(int),0,Q-1)
    # weeds that the old grid could never spray
    ox=int(W*g/c)+1; oy=int(H*g/c)+1; o1=np.minimum(((np.arange(vh)+.5)*sg/c).astype(int),oy-1); o2=np.minimum(((np.arange(vw)+.5)*sg/c).astype(int),ox-1); oi=(o1[:,None]*ox+o2[None]).ravel(); ova=np.bincount(oi,V.ravel(),ox*oy)/np.maximum(np.bincount(oi,minlength=ox*oy),1)
    old=np.bincount(J,ova[np.floor((yy+.5)*g/c).astype(int)*ox+np.floor((xx+.5)*g/c).astype(int)]>=.5)/tot
    yc=(np.arange(vh)+.5)*S; xc=(np.arange(vw)+.5)*S; sy=cell(yc,np.zeros(vh))[0]; sx=cell(np.zeros(vw),xc)[1]; iny=((yc%C)>=B)&((yc%C)<B+T); inx=((xc%C)>=B)&((xc%C)<B+T); si=np.where(iny[:,None]&inx[None],sy[:,None]*nx+sx[None],N).ravel(); N0=N; N=N+1
    cnt=np.bincount(si,minlength=N).astype(float); va=np.bincount(si,V.ravel(),N)/np.maximum(cnt,1); va[-1]=0; va=np.where(va>=.5,va,0); od=np.argsort(si,kind='stable'); st=np.flatnonzero(np.r_[True,np.diff(si[od])>0]); us=si[od][st]; ce=np.flatnonzero(va>0); cy,cx=np.divmod(ce,nx)
    cb_=(cy//Q)*100+cx//Q; ub=np.unique(np.r_[pb,cb_]); pi=np.searchsorted(ub,pb); cb=np.searchsorted(ub,cb_); r=np.random.default_rng(1); WB=np.vstack([np.ones(len(ub)),r.multinomial(len(ub),np.ones(len(ub))/len(ub),NB)]); sc={}
    for key,(how,a) in SM.items():
        if how=='max': v=np.zeros(N); v[us]=np.maximum.reduceat(a.ravel()[od],st)
        else: v=np.bincount(si,a.ravel(),N)/np.maximum(cnt,1)
        sc[key]=v
    for sig in SIG:
        sh=np.zeros((1,2)) if sig==0 else np.random.default_rng(3).normal(0,sig,(NSH,2)); sh=sh if sig==0 else np.r_[sh,-sh]; GG=[]
        for dx,dy in sh:
            a,b=cell(yy+.5,xx+.5,dy,dx); u,i=np.unique(J.astype(np.int64)*N+a.astype(np.int64)*nx+b,return_inverse=True); GG.append((u//N,u%N,np.bincount(i)/tot[u//N]))
        if sig==0: new=np.bincount(GG[0][0],GG[0][2]*(va[GG[0][1]]>0),Np); unc.append((mo,m,Np,round((old<.5).mean()*100,2),round((new<.5).mean()*100,2)))
        K=dict(sc)
        if sig==0: K[NETS[0],'perfect']=np.bincount(GG[0][1],GG[0][2],N)
        for (n,nm),s in K.items():
            if nm.startswith('count_blur') and nm!=f'count_blur{sig}': continue
            s=np.where(va>0,s,-1.); cr=np.concatenate([crit(*x,s,Np) for x in GG]); cr=np.where(cr<0,s[ce].min(),cr); w1=np.tile(pi,len(GG)); v=curve(cr,np.ones(len(cr)),s[ce],va[ce],LV)
            boot[mo,m,sig,n,nm]=np.array([curve(cr,W_[w1]*1.,s[ce],va[ce]*W_[cb],(.05,))[0] for W_ in WB]); rows.append(dict(mode=mo,map=m,sigma=sig,net=n,rule=nm,area2=v[0],area5=v[1],area10=v[2]))
    print('eval',mo,m,round(time.time()-t0),'s',flush=True)
R=pd.DataFrame(rows); R.to_csv(OUT+'/wg_area.csv',index=False); np.savez_compressed(OUT+'/wg_boot.npz',**{'|'.join(map(str,k)):v for k,v in boot.items()}); K=pd.DataFrame(cal); K.to_csv(OUT+'/wg_quality.csv',index=False); print(K.round(3).to_string())
for mo in ('pb','old'):
    for sig in SIG: print(f'\nSPRAYED AREA % at 5% escapes, 10 cm cells, trained on {mo}, position error SD {sig} m (mean of networks)'); print((R[(R['mode']==mo)&(R.sigma==sig)].pivot_table(index='rule',columns='map',values='area5')*100).round(1).to_string())
U=pd.DataFrame(unc,columns=['mode','map','weeds','cannot be sprayed %, old grid','new grid']); print('\n',U.to_string())
print('\nCONFIRMATION, ens = version 2 (the only pass/fail line is: pb SD 0.0 count vs seg ens): relative change in area at 5% escapes; baseline = best simple rule per map with hindsight. pb = trained on PhenoBench training tiles, old = trained on the two earlier fields only')
for mo in ('pb','old'):
    al=[k[1] for k in boot if k[0]==mo and k[4]=='perfect']; real=[m for m in al if boot[mo,m,0.,NETS[0],'perfect'][0]<.5] or al; print(mo,'maps used',real)
    for sig in SIG:
        for nm,tag in ([(f'count_blur{sig}','seg')] if sig else [(v,'seg') for v in ['count']]+[('count','own')]):
            for n in NETS:
                X=[boot[mo,m,sig,n,nm]/np.min([boot[mo,m,sig,n,f'{tag}_{b}'] for b in [f'margin{b}' for b in MG]+['mean']],0)-1 for m in real if (mo,m,sig,n,nm) in boot and (mo,m,sig,n,'seg_mean') in boot]
                if X: dl=np.mean(X,0)*100; print(f'{mo} SD {sig} {nm:14s} vs {tag:4s}{n:7s} {dl[0]:+.1f} ({np.percentile(dl[1:],2.5):+.1f} to {np.percentile(dl[1:],97.5):+.1f})  per map',[round(float(x[0])*100,1) for x in X])
print('total',round(time.time()-t0),'s')
