# p7-07: networks that also predict EXPECTED WEEDS (every plant counts 1, whatever its size); same folds, length and settings as p7-02
import os, sys, glob, subprocess, time, textwrap
OUT=os.environ.get('P7_OUT2','/kaggle/working'); TEST=os.environ.get('P7_TEST')
subprocess.run([sys.executable,'-m','pip','-q','install','segmentation-models-pytorch'],check=False)
c=glob.glob('/kaggle/input/**/prep/plants.csv',recursive=True); PREP=os.environ.get('P7_PREP') or os.path.dirname(c[0]); print('prep',PREP)
open(OUT+'/train.py','w').write(textwrap.dedent('''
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
    loss=loss+ln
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
    P=(P/np.maximum(N,1e-6))[:,C:C+H,C:C+W]; np.savez_compressed(f'{OUT}/pred_{NET}_f{FOLD}_{m}.npz',weed=np.where(te,np.round(P[1]*255),0).astype('uint8'),crop=np.where(te,np.round(P[0]*255),0).astype('uint8'),dens=np.where(te,np.round(np.clip(np.log(P[2]+1e-9)-np.log(1e-9),0,25)*10),0).astype('uint8'))
print(NET,FOLD,'finished',round(time.time()-t0),'s',flush=True)
'''))
import torch
ng=max(1,torch.cuda.device_count()); print('GPUs',torch.cuda.device_count())
ITS=int(os.environ.get('P7_ITS',4000)); BS=int(os.environ.get('P7_BS',16)); FOLDS=range(4)
NETS=os.environ.get('P7_NETS','mnv3,r50,mitb2').split(',')
jobs=[(n,f) for n in NETS for f in FOLDS]; run={}; fail=[]; t0=time.time()
while jobs or run:
    for g in range(ng):
        if g not in run and jobs:
            n,f=jobs.pop(0); L=open(f'{OUT}/log_{n}_{f}.txt','w')
            run[g]=(subprocess.Popen([sys.executable,OUT+'/train.py',n,str(f),PREP,OUT,str(ITS),str(BS)],stdout=L,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g))),n,f)
    for g in list(run):
        p,n,f=run[g]
        if p.poll() is not None:
            tx=open(f'{OUT}/log_{n}_{f}.txt').read(); print(f'[{time.time()-t0:.0f}s] {n} fold {f} exit {p.returncode}:',tx.strip().splitlines()[-1][:300],flush=True)
            if p.returncode: fail.append((n,f)); print(tx[-1500:])
            del run[g]
    time.sleep(1 if TEST else 5)
print('failed',fail)
open(OUT+'/gate3.py','w').write(textwrap.dedent('''
import sys,glob,os,numpy as np,pandas as pd
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier
def fixv(PREP,m,v):
    if m!='train_test_220601_beets': return v
    w=np.load(PREP+'/train_test_220516_beets.npz')['valid']; o=np.zeros_like(v); h=min(v.shape[0],w.shape[0]); k=min(v.shape[1],w.shape[1]); o[:h,:k]=w[:h,:k]; return v&o
PREP,OUT=sys.argv[1],sys.argv[2]; NB=int(sys.argv[3]); pd.set_option('display.width',220)
P=pd.read_csv(PREP+'/plants.csv'); maps=pd.read_csv(PREP+'/maps.csv'); nets=sorted({os.path.basename(p).split('_')[1] for p in glob.glob(OUT+'/pred_*.npz')})
rng=np.random.default_rng(0); out=[]; perf=[]
for m in maps['map']:
    z=np.load(f'{PREP}/{m}.npz'); lab,pid,val=z['lab'],z['pid'],fixv(PREP,m,z['valid']); g=float(z['g']); q=P[P['map']==m].copy().sort_values('pid'); ids=q.pid.values
    r=np.clip(((z['origin'][1]-q.y)/g).astype(int),0,lab.shape[0]-1); c=np.clip(((q.x-z['origin'][0])/g).astype(int),0,lab.shape[1]-1)
    q['valid']=val[r,c]; q['dcrop']=(ndi.distance_transform_edt(lab!=1)*g)[r,c]; grey=z['im'].mean(2)
    q['bright']=ndi.uniform_filter(grey.astype('float32'),143)[r,c]
    t=cKDTree(q[['x','y']]); q['dens']=np.array([len(a)-1 for a in t.query_ball_point(q[['x','y']],.5)])
    for n in nets:
        w=np.zeros(lab.shape,'uint8'); cr=w.copy()
        for f in glob.glob(f'{OUT}/pred_{n}_f*_{m}.npz'): a=np.load(f); w=np.maximum(w,a['weed']); cr=np.maximum(cr,a['crop'])
        np.savez_compressed(f'{OUT}/weed_{n}_{m}.npz',weed=w)
        for th in (.3,.5,.7):
            b=w>=th*255; L,k=ndi.label(b); sz=np.bincount(L.ravel()); b=(sz[L]>=8)&(L>0)
            q[f'frac_{n}_{th}']=ndi.mean(b,pid,ids)
            if th==.5:
                T=(lab==2)&val; X=b&val; tp=(T&X).sum(); L2,k2=ndi.label(X); hit=ndi.maximum(pid>0,L2,np.arange(1,k2+1)) if k2 else np.array([])
                perf.append(dict(net=n,map=m,iou_weed=tp/max(1,(T|X).sum()),blob_precision=np.mean(hit) if k2 else np.nan))
    out.append(q)
A=pd.concat(out); A=A[A.valid].reset_index(drop=True); A['field']=np.where(A['loc'].str.startswith('beets'),'beets','maize'); A.to_csv(OUT+'/plants_pred.csv',index=False)
R=pd.DataFrame(perf)
rc=A.groupby('map').apply(lambda d: pd.Series({n:(d[f'frac_{n}_0.5']>=.25).mean() for n in nets}|{'n':len(d)}),include_groups=False); print('\\nPLANT RECALL (p>=0.5, >=25% of plant)\\n',rc.round(3).to_string())
print('\\nweed IoU\\n',R.pivot(index='map',columns='net',values='iou_weed').round(3).to_string()); print('\\nblob precision\\n',R.pivot(index='map',columns='net',values='blob_precision').round(3).to_string())
A['bx']=np.floor(A.x/2).astype(int); A['by']=np.floor(A.y/2).astype(int); A['blk']=pd.factorize(A['loc']+'_'+A.bx.astype(str)+'_'+A.by.astype(str))[0]
A['lsize']=np.log(A.area_cm2); A['sq']=A.groupby('map').lsize.transform(lambda s:pd.qcut(s,5,labels=False,duplicates='drop')); A['dq']=A.groupby('map').dens.transform(lambda s:pd.qcut(s,5,labels=False,duplicates='drop'))
A['mc']=pd.factorize(A['map'])[0]; A['sc']=pd.factorize(A.species)[0]
def pairs(lo,hi):
    I=[];J=[]
    for m,ix in A.groupby('map').groups.items():
        ix=np.asarray(ix); p=cKDTree(A.loc[ix,['x','y']]).query_pairs(hi,output_type='ndarray')
        if len(p):
            d=np.linalg.norm(A.loc[ix[p[:,0]],['x','y']].values-A.loc[ix[p[:,1]],['x','y']].values,axis=1); p=p[d>lo]; I.append(ix[p[:,0]]); J.append(ix[p[:,1]])
    return np.concatenate(I),np.concatenate(J)
PR={k:pairs(*k) for k in [(.05,.1),(.1,.25),(.25,.5),(.5,1.),(1.,2.),(2.,3.),(.05,.5)]}
def ratio(mis,p,I,J,s,blk,nb):
    s2=s[I]; I,J=I[s2],J[s2]; o=mis[I]*mis[J]; e=p[I]*p[J]; est=o.sum()/e.sum(); b=blk[I]; ub,b=np.unique(b,return_inverse=True); so=np.bincount(b,o); se=np.bincount(b,e)
    W=rng.multinomial(len(ub),np.ones(len(ub))/len(ub),nb); v=(W@so)/np.maximum(W@se,1e-9); return est,*np.percentile(v,[2.5,97.5]),len(I)
res=[]
for n in nets:
  for th in (.3,.5,.7):
    mis=(A[f'frac_{n}_{th}']<.25).astype(float).values; s=pd.Series(mis)
    pa=s.groupby(A['map']).transform('mean').values; pb=s.groupby([A['map'],A.dq]).transform('mean').values
    X=A[['lsize','sc','dens','dcrop','bright','mc']].values; pc=np.zeros(len(A)); gk=A.blk.values%5
    for k in range(5):
        tr=gk!=k
        if len(np.unique(mis[tr]))<2: pc[~tr]=mis[tr].mean(); continue
        pc[~tr]=HistGradientBoostingClassifier(max_iter=150,learning_rate=.05,min_samples_leaf=30,l2_regularization=1.,categorical_features=[1,5],random_state=0).fit(X[tr],mis[tr]).predict_proba(X[~tr])[:,1]
    if th==.5: A[f'pmiss_{n}']=pc
    for fld in ('maize','beets','all'):
        S=(A.field==fld).values if fld!='all' else np.ones(len(A),bool)
        for k,(I,J) in PR.items():
            if th!=.5 and k!=(.05,.5): continue
            for nm,p in (('a map',pa),('b density',pb),('c size+species+more',pc)):
                e,l,h,N=ratio(mis,p,I,J,S,A.blk.values,NB); res.append(dict(net=n,th=th,field=fld,dist=f'{k[0]}-{k[1]}',null=nm,ratio=e,lo=l,hi=h,pairs=N,miss=mis[S].mean()))
Q=pd.DataFrame(res); Q.to_csv(OUT+'/gate3.csv',index=False); A.to_csv(OUT+'/plants_pred.csv',index=False)
Q['txt']=Q.ratio.map('{:.2f}'.format)+' ('+Q.lo.map('{:.2f}'.format)+'-'+Q.hi.map('{:.2f}'.format)+')'
print('\\nGATE 3: distance 0.05-0.5 m, ratio of joint misses to expected (95% CI, 2 m blocks)'); print(Q[Q.dist=='0.05-0.5'].pivot(index=['net','th','field','miss','pairs'],columns='null',values='txt').to_string())
print('\\nby distance, p>=0.5'); print(Q[(Q.th==.5)&(Q.field!='all')].pivot(index=['net','field','null'],columns='dist',values='txt')[[f'{a}-{b}' for a,b in PR]].to_string())
print('\\nmiss rate by size quintile / species'); print(pd.concat([pd.DataFrame({n:(A[f'frac_{n}_0.5']<.25).groupby([A.field,A.sq]).mean() for n in nets}),]).round(3).to_string()); print(pd.DataFrame({n:(A[f'frac_{n}_0.5']<.25).groupby([A.field,A.species]).mean() for n in nets}|{'n':A.groupby(['field','species']).size()}).round(3).to_string())
'''))
r=subprocess.run([sys.executable,OUT+'/gate3.py',PREP,OUT,'2000' if not TEST else '50'],capture_output=True,text=True); print(r.stdout); print(r.stderr[-3000:])
print('total',round(time.time()-t0),'s')
