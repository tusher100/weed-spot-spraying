# p7-15: PhenoBench -> 3.5 mm mosaics of 1.0 m tiles (10 x 10 full spray cells). Data facts only, no model, no result
import os,glob,time,zipfile,subprocess,numpy as np,cv2,collections
from scipy import ndimage as ndi
t0=time.time(); OUT=os.environ.get('P7_OUT','/kaggle/working'); TMP=os.environ.get('P7_TMP','/kaggle/tmp'); os.makedirs(TMP,exist_ok=True); os.makedirs(OUT+'/pb',exist_ok=True); R=os.environ.get('P7_PB')
if not R:
    subprocess.run(['wget','-q','-c','--tries=5','-O',TMP+'/pb.zip','https://www.phenobench.org/data/PhenoBench-v110.zip'],check=True); print('zip GB',os.path.getsize(TMP+'/pb.zip')/1e9,round(time.time()-t0),'s',flush=True)
    z=zipfile.ZipFile(TMP+'/pb.zip'); L=[n for n in z.namelist() if any(f'/{s}/{k}/' in n for s in('train','val') for k in('images','semantics','plant_instances')) and n.endswith('.png')]; print(len(L),L[:2]); z.extractall(TMP+'/pb',L); R=os.path.dirname(os.path.dirname(os.path.dirname(glob.glob(TMP+'/pb/**/train/images/*.png',recursive=True)[0])))
G=.0035; T=286; B=64; C=T+2*B; F=int(round(1024*.001/G)); ix=np.minimum(((np.arange(F)+.5)*1024/F).astype(int),1023)[:T]; Q=10; c=.1
print('tile px at 3.5 mm',F,'kept',T,'=',round(T*G,3),'m')
for sp,ro in (('train','tr'),('val','te')):
    grp=collections.defaultdict(list)
    for p in sorted(glob.glob(f'{R}/{sp}/images/*.png')): grp[os.path.basename(p)[:5]].append(p)
    for d,L in sorted(grp.items()):
        nc=20; nr=-(-len(L)//nc); S=(nr*C,nc*C); im=np.zeros(S+(3,),'uint8'); lab=np.zeros(S,'uint8'); val=np.zeros(S,bool); pid=np.zeros(S,'int32'); k=0; lost=0; noid=0; wp=0; per=[]
        for i,p in enumerate(L):
            b=os.path.basename(p); a=cv2.cvtColor(cv2.imread(p),cv2.COLOR_BGR2RGB); s=cv2.imread(f'{R}/{sp}/semantics/{b}',-1); q=cv2.imread(f'{R}/{sp}/plant_instances/{b}',-1).astype('int64'); w=(s==2)|(s==4); q=np.where(w,q,0); n0=w&(q==0); noid+=n0.sum(); wp+=w.sum(); cc,_=ndi.label(n0); q=np.where(n0,cc+q.max(),q)
            u,j=np.unique(q,return_inverse=True); q=j.reshape(q.shape)+(0 if u[0]==0 else 1); l=np.where((s==1)|(s==3),1,np.where(w,2,0)); q2=q[ix][:,ix]; l2=l[ix][:,ix]; lost+=len(np.unique(q[:1001,:1001]))-len(np.unique(q2)); u,j=np.unique(q2,return_inverse=True); q2=j.reshape(q2.shape); n=q2.max(); y,x=divmod(i,nc); y*=C; x*=C
            full=cv2.resize(a,(F,F),interpolation=cv2.INTER_AREA); e=cv2.copyMakeBorder(full,B,B,B,B,cv2.BORDER_REFLECT)[:C,:C]; im[y:y+C,x:x+C]=e; o=np.s_[y+B:y+B+T,x+B:x+B+T]; lab[o]=l2; val[o]=True; pid[o]=np.where(q2>0,q2+k,0); k+=n
            if n:   # perfect detection: cells needed, most weed share first
                yy,xx=np.nonzero(q2); J=q2[yy,xx]; ce=np.minimum((yy+.5)*G//c,Q-1).astype(int)*Q+np.minimum((xx+.5)*G//c,Q-1).astype(int); per.append(len(np.unique(ce))/Q/Q)
            else: per.append(0)
        np.savez_compressed(f'{OUT}/pb/pb_{d}_{ro}.npz',im=im,lab=lab,valid=val,pid=pid,origin=np.array([0.,0.]),g=G); ar=np.bincount(pid.ravel())[1:]*G*G*1e4
        print(d,ro,'tiles',len(L),'weeds',k,'too small to keep',lost,'per m2',round(k/(val.sum()*G*G),1),'weed cover %',round((lab[val]==2).mean()*100,2),'crop %',round((lab[val]==1).mean()*100,2),'weed px without plant id %',round(100*noid/max(wp,1),2),'cells touching a weed %',round(np.mean(per)*100,1),'weed cm2 10/50/90 %',np.percentile(ar,[10,50,90]).round(2) if k else '',round(time.time()-t0),'s',flush=True)
