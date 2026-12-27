# p7-24: plant-weighted segmentation on the two other data sets (CognitiveWeeding, 4 folds; WeedsGalore, official training tiles), same settings as p7-02, p7-07 and p7-11, then all routes with the same rules. Reading fixed before the run: docs/Paper7_Plan_v4_fixes.md
import os, sys, glob, time, zipfile, json, base64, zlib, io, numpy as np, pandas as pd, warnings, cv2
warnings.filterwarnings('ignore'); t0=time.time(); OUT=os.environ.get('P7_OUT3','/kaggle/working'); TMP=os.environ.get('P7_TMP','/kaggle/tmp'); os.makedirs(TMP,exist_ok=True); pd.set_option('display.width',250)
E=os.environ.get; I='/kaggle/input/**/'; al=glob.glob(I+'plants_pred.csv',recursive=True)
P0=E('P7_PRED') or [os.path.dirname(p) for p in al if 'p7-02' in p][0]; P1=E('P7_PRED1') or [os.path.dirname(p) for p in al if 'p7-07' in p][0]
PREP=E('P7_PREP') or os.path.dirname(glob.glob(I+'prep/plants.csv',recursive=True)[0]); ZP=E('P7_WG') or glob.glob(I+'weedsgalore.zip',recursive=True)[0]
PWG=E('P7_PD') or os.path.dirname(glob.glob(I+'pred_mnv3_count_wg_wg_*.npz',recursive=True)[0]);
NETS=E('P7_NETS','mnv3,r50,mitb2').split(','); print(P0,P1,PREP,PWG,NETS,flush=True)
import subprocess, textwrap
OUT=os.environ.get('P7_OUT2','/kaggle/working'); TEST=E('P7_TEST'); WG=TMP+'/wgprep'; os.makedirs(WG,exist_ok=True); subprocess.run([sys.executable,'-m','pip','-q','install','segmentation-models-pytorch'],check=False)
D=TMP+'/wg'; zipfile.ZipFile(ZP).extractall(D); S=json.load(open(D+'/samples.json'))['samples']; G=.0035; T=int(round(600*.0025/G)); B=64; C=T+2*B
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
    miss=((lab==2)&(pid==0)).sum()/max(1,(lab==2).sum()); np.savez_compressed(f'{WG}/wg_{d}_{ro}.npz',im=im,lab=lab,valid=val,pid=pid,origin=np.array([0.,0.]),g=G)
    print(d,ro,'tiles',len(L),'weeds',k,'lost at 3.5 mm',lost,'per m2',round(k/(val.sum()*G*G),1),'weed cover %',round((lab[val]==2).mean()*100,2),'weed pixels without plant id',round(miss,4),flush=True)
open(OUT+'/train_cw.py','w').write(textwrap.dedent('''
import sys, os, glob, time, numpy as np, pandas as pd, cv2, torch, torch.nn.functional as F, segmentation_models_pytorch as smp
cv2.setNumThreads(0)
NET,FOLD,PREP,OUT,ITS,BS=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4],int(sys.argv[5]),int(sys.argv[6]); C=128 if ITS<10 else 256
def fixv(PREP,m,v):
    if m!='train_test_220601_beets': return v
    w=np.load(PREP+'/train_test_220516_beets.npz')['valid']; o=np.zeros_like(v); h=min(v.shape[0],w.shape[0]); k=min(v.shape[1],w.shape[1]); o[:h,:k]=w[:h,:k]; return v&o
dev='cuda' if torch.cuda.is_available() else 'cpu'
maps=pd.read_csv(PREP+'/maps.csv'); D={}
for m in maps['map']:
    z=np.load(f'{PREP}/{m}.npz'); v=fixv(PREP,m,z['valid']); pid=z['pid']*v; n=np.bincount(pid.ravel()); n[0]=1; q=1/np.maximum(n,1).astype('float32'); q[0]=0; D[m]=dict(im=z['im'],lab=np.where(v,z['lab'],255).astype('uint8'),o=z['origin'],g=float(z['g']),q=q[pid])
lm=dict(zip(maps['map'],maps['loc'])); B={}
for m,d in D.items():
    H,W=d['lab'].shape; b=(d['o'][0],d['o'][1]-H*d['g'],d['o'][0]+W*d['g'],d['o'][1]); q=B.get(lm[m]); B[lm[m]]=b if q is None else (min(b[0],q[0]),min(b[1],q[1]),max(b[2],q[2]),max(b[3],q[3]))
def foldmap(m):   # same place, same fold, on every date
    d=D[m]; H,W=d['lab'].shape; l=lm[m]; b=B[l]; x=d['o'][0]+(np.arange(W)+.5)*d['g']; y=d['o'][1]-(np.arange(H)+.5)*d['g']
    R=(x>(b[0]+b[2])/2).astype(int)[None,:]; U=(y>(b[1]+b[3])/2).astype(int)[:,None]
    if l in('maize_main','beets_main'): return np.broadcast_to(R+2*U,(H,W)).astype('uint8')
    if l=='cirsium': return np.broadcast_to(1+R,(H,W)).astype('uint8')
    return np.full((H,W),{'beets_val':2,'maize_val1':3,'maize_val2':0}[l],'uint8')
fm={m:foldmap(m) for m in D}
T={m:np.where(fm[m]==FOLD,255,d['lab']).astype('uint8') for m,d in D.items()}
wt={m:(T[m]!=255).sum() for m in D}; ms=[m for m in D if wt[m]>5000]; pr=np.array([wt[m] for m in ms],float); pr/=pr.sum()
idx={m:np.flatnonzero(T[m]!=255) for m in ms}; wid={m:np.flatnonzero(T[m]==2) for m in ms}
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
    if True:   # plant-weighted segmentation: each weed plant has the same total weight, total weight of all weed pixels unchanged
        w1=torch.where(y==2,e/(e[y==2].mean()+1e-12),torch.ones_like(e))*v; cl=torch.where(y==2,2.,1.)*w1; ce=F.cross_entropy(o,y,ignore_index=255,reduction='none')
        loss=(ce*cl).sum()/cl.sum()+1-(2*(w1*p*t).sum()+1)/((w1*p).sum()+(w1*t).sum()+1)
    opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step(); al=.98*al+.02*loss.item() if k else loss.item()
    if k%1000==0 or k==ITS-1: print(NET,FOLD,k,round(al,3),round(time.time()-t0),'s',flush=True)
torch.save(net.state_dict(),f'{OUT}/{NET}_f{FOLD}.pt'); net.eval(); hann=np.outer(np.hanning(C+2)[1:-1],np.hanning(C+2)[1:-1]).astype('float32')+1e-3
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
    P=(P/np.maximum(N,1e-6))[:,C:C+H,C:C+W]; np.savez_compressed(f'{OUT}/pred_{NET}_wseg_f{FOLD}_{m}.npz',weed=np.where(te,np.round(P[1]*255),0).astype('uint8'),crop=np.where(te,np.round(P[0]*255),0).astype('uint8'),dens=np.where(te,np.round(np.clip(np.log(P[2]+1e-9)-np.log(1e-9),0,25)*10),0).astype('uint8'))
print(NET,FOLD,'finished',round(time.time()-t0),'s',flush=True)
'''))
import torch
ng=max(1,torch.cuda.device_count()); print('GPUs',torch.cuda.device_count())
ITS=int(os.environ.get('P7_ITS',4000)); BS=int(os.environ.get('P7_BS',16)); FOLDS=range(4)
open(OUT+'/train.py','w').write(textwrap.dedent('''
import sys, os, glob, time, numpy as np, pandas as pd, cv2, torch, torch.nn.functional as F, segmentation_models_pytorch as smp
cv2.setNumThreads(0)
NET,HEAD,MODE,PREP,WG,OUT,ITS,BS=sys.argv[1:7]+[int(sys.argv[7]),int(sys.argv[8])]; FOLD=0; TAG=f'{NET}_{HEAD}_{MODE}'; C=128 if ITS<10 else 256
def fixv(PREP,m,v):
    if m!='train_test_220601_beets': return v
    w=np.load(PREP+'/train_test_220516_beets.npz')['valid']; o=np.zeros_like(v); h=min(v.shape[0],w.shape[0]); k=min(v.shape[1],w.shape[1]); o[:h,:k]=w[:h,:k]; return v&o
dev='cuda' if torch.cuda.is_available() else 'cpu'
D={}; fm={}
src=[(WG,p) for p in sorted(glob.glob(WG+'/wg_*.npz'))]+([(PREP,p) for p in sorted(glob.glob(PREP+'/*.npz'))] if MODE=='cw' else [])
for R_,p in src:
    m=os.path.basename(p)[:-4]; z=np.load(p); v=fixv(PREP,m,z['valid']); pid=z['pid']*v; n=np.bincount(pid.ravel()); n[0]=1; q=1/np.maximum(n,1).astype('float32'); q[0]=0
    D[m]=dict(im=z['im'],lab=np.where(v,z['lab'],255).astype('uint8'),g=float(z['g']),q=q[pid]); fm[m]=np.full(v.shape,0 if R_==WG and (MODE=='cw' or m.endswith('_te')) else 1,'uint8')
T={m:np.where(fm[m]==FOLD,255,d['lab']).astype('uint8') for m,d in D.items()}
wt={m:(T[m]!=255).sum() for m in D}; ms=[m for m in D if wt[m]>5000]; pr=np.array([wt[m] for m in ms],float); pr/=pr.sum()
idx={m:np.flatnonzero(T[m]!=255) for m in ms}; wid={m:np.flatnonzero(T[m]==2) for m in ms}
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
    if HEAD=='wseg':   # plant-weighted segmentation: each weed plant has the same total weight, total weight of all weed pixels unchanged
        w1=torch.where(y==2,e/(e[y==2].mean()+1e-12),torch.ones_like(e))*v; cl=torch.where(y==2,2.,1.)*w1; ce=F.cross_entropy(o,y,ignore_index=255,reduction='none')
        loss=(ce*cl).sum()/cl.sum()+1-(2*(w1*p*t).sum()+1)/((w1*p).sum()+(w1*t).sum()+1)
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
ng=max(1,torch.cuda.device_count()); print('GPUs',torch.cuda.device_count()); ITS=int(os.environ.get('P7_ITS',4000)); BS=int(os.environ.get('P7_BS',16)); ITS=int(E('P7_ITS',4000)); BS=int(E('P7_BS',16)); import torch
jobs=[('wg',n) for n in NETS]+[(f,n) for n in NETS for f in range(4)]; GP=['0','1'][:torch.cuda.device_count()] if torch.cuda.is_available() else ['']; R_={}; fail=[]; t0=time.time()
while jobs or R_:
    for g in list(R_):
        if R_[g][0].poll() is not None:
            q,t=R_.pop(g); print(t,'exit',q.returncode,open(f'{OUT}/log_{t}.txt').read().strip().split('\n')[-1][-150:],round(time.time()-t0),'s',flush=True); fail+=[t]*(q.returncode!=0)
    for g in GP:
        if g not in R_ and jobs:
            k,n=jobs.pop(0); t=f'{n}_wseg_{k}'; cmd=[OUT+'/train.py',n,'wseg','wg',PREP,WG,OUT] if k=='wg' else [OUT+'/train_cw.py',n,str(k),PREP,OUT]
            R_[g]=(subprocess.Popen([sys.executable,*cmd,str(ITS),str(BS)],stdout=open(f'{OUT}/log_{t}.txt','w'),stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g)),t)
    time.sleep(3)
print('failed',fail); print(len(glob.glob(OUT+'/pred_*')),'prediction files')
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
    m=f'wg_{d}_te'; z0=np.zeros(val.shape,'float32')
    if '06-15' in d: continue
    for ds,w,q_ in (('seg',avg([np.load(f'{PWG}/pred_{n}_seg_wg_{m}.npz')['weed']/255. for n in NETS]),z0),('wseg',avg([np.load(f'{OUT}/pred_{n}_wseg_wg_{m}.npz')['weed']/255. for n in NETS]),z0),('count',z0,avg([dd(np.load(f'{PWG}/pred_{n}_count_wg_{m}.npz')['dens']) for n in NETS]))): RR=np.random.default_rng(7); run(ds,m,dict(pid=pid),w,w,q_,val,T,15)
A=pd.read_csv(P0+'/plants_pred.csv')
for m in dict.fromkeys(A['map']):
    z=np.load(f'{PREP}/{m}.npz'); val=fixv(m,z['valid']); pid=z['pid'].copy(); pid[~np.isin(pid,A[A['map']==m].pid.values)]=0; L=[]; WN=[]; assert glob.glob(f'{P1}/pred_{NETS[0]}_f*_{m}.npz') or E('P7_MK')
    for n in NETS:
        d=0; w2=0
        for f in glob.glob(f'{P1}/pred_{n}_f*_{m}.npz'): r_=np.load(f); d=np.maximum(d,r_['dens']); w2=np.maximum(w2,r_['weed'])
        L.append(dd(d)); WN.append(w2/255.)
    z0=np.zeros(val.shape,'float32'); wq=[]
    for n in NETS:
        w=0
        for f in glob.glob(f'{OUT}/pred_{n}_wseg_f*_{m}.npz'): w=np.maximum(w,np.load(f)['weed'])
        wq.append(w/255.)
    for ds,w,q_ in (('seg',avg([np.load(f'{P0}/weed_{n}_{m}.npz')['weed']/255. for n in NETS]),z0),('wseg',avg(wq),z0),('count',z0,avg(L))): RR=np.random.default_rng(7); run(ds,m,dict(pid=pid,origin=z['origin']),w,w,q_,val,None,None)
SI=[f'margin{b}' for b in MG]+['mean']; q=lambda d:'%+.1f (%+.1f to %+.1f)'%(d[0],np.percentile(d[1:],2.5),np.percentile(d[1:],97.5))
def best(ds,m,sd,fr,bl): K=(['cnt'] if sd==0 or not bl else ['cntblur']) if ds=='count' else SI+(['meanblur','maxblur'] if bl else []); return np.min([RES[ds,m,sd,fr,k] for k in K],0),min(K,key=lambda k:RES[ds,m,sd,fr,k][0])
for DS_,MS in (('WeedsGalore',[m for m in dict.fromkeys(a[1] for a in RES) if m.startswith('wg')]),('CognitiveWeeding',[m for m in dict.fromkeys(a[1] for a in RES) if not m.startswith('wg')])):
  for sd in (0.,.02):
      for fr in (.5,1.):
          for bl in ((0,) if sd==0 else (0,1)):
              print(f'== {DS_} position error {sd} part {fr} blurred maps allowed {bl}')
              for ds in ('seg','wseg','count'): print('AREA',ds,[round(float(best(ds,m,sd,fr,bl)[0][0])*100,1) for m in MS],[best(ds,m,sd,fr,bl)[1] for m in MS],'| against normal seg',q(np.mean([best(ds,m,sd,fr,bl)[0]/best('seg',m,sd,fr,bl)[0]-1 for m in MS],0)*100),'| count against this',q(np.mean([best('count',m,sd,fr,bl)[0]/best(ds,m,sd,fr,bl)[0]-1 for m in MS],0)*100))
np.savez_compressed(OUT+'/routes.npz',**{'|'.join(map(str,k)):v for k,v in RES.items()}); print('total',round(time.time()-t0),'s')
