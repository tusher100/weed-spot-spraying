# p7-17: version 2 (three networks averaged): cutoff from labelled patches on all three data sets, and example tiles. Rules fixed before the run (docs/Paper7_Plan_v3.md)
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
def crit(J,C,w,s,N):
    o=np.lexsort((-s[C],J)); j,v,p=J[o],s[C[o]],w[o]; cs=np.cumsum(p); st=np.r_[0,np.flatnonzero(np.diff(j))+1]; base=np.r_[0,cs[st[1:]-1]]; run=cs-np.repeat(base,np.diff(np.r_[st,len(j)])); idx=np.flatnonzero(run>=.5-1e-9)
    out=np.full(N,-np.inf); jj,f=np.unique(j[idx],return_index=True); out[jj]=v[idx[f]]; return out
def hind(cr,s,wa,a=.05):   # cutoff and area at 5% escapes, weeds known
    o=np.sort(cr); t=o[min(int(np.ceil(a*len(o)+1e-9))-0,len(o)-1)] if False else o[min(np.searchsorted(np.cumsum(np.ones(len(o))),a*len(o)+1e-9),len(o)-1)]; return t,wa[s>=t].sum()/wa.sum()
dd=lambda d:np.where(d>0,np.exp(d/10.)*1e-9,0).astype('float32')
allr=[]; info=[]
def run(ds,m,z,w,dens,val,T,Q,keep=None):   # T None: one large map with 2 m blocks; else tiles of T px with border B
    pid=z['pid']*val; H,W=val.shape; yy,xx=np.nonzero(pid); u0,J=np.unique(pid[yy,xx],return_inverse=True); Np=len(u0); tot=np.bincount(J).astype(float); f0=np.zeros(Np,int); f0[J[::-1]]=np.arange(len(J))[::-1]
    V=blk(val.astype('float32'),np.mean); vh,vw=V.shape; w=cv2.blur(w,(3,3))*val; wm=blk(w,np.max); wa_=blk(w,np.mean); D=blk(dens*val,np.sum); SM={}
    for b in MG:
        r=int(round(b/sg)); SM[f'margin{b}']=('max',wm if r==0 else cv2.dilate(wm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))))
    SM['mean']=('sum',wa_); SM['count0.0']=('sum',D); SM['count0.02']=('sum',cv2.GaussianBlur(D,(0,0),.02/sg))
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
    K=KP[ds]; MK=float(E("P7_MK","2")); bn=np.bincount(pi,minlength=nb).astype(float)
    for sig in SIG:
        sh=np.zeros((1,2)) if sig==0 else np.random.default_rng(3).normal(0,sig,(NSH,2)); sh=sh if sig==0 else np.r_[sh,-sh]; GG=[]
        for dx,dy in sh: u,i=np.unique(J.astype(np.int64)*N+cell(dy,dx),return_inverse=True); GG.append((u//N,u%N,np.bincount(i)/tot[u//N]))
        def cr_(s): x=[crit(*g,s,Np) for g in GG]; return [np.where(q<0,s[ce].min(),q) for q in x]
        CR={k:cr_(s) for k,s in sc.items()}; HS={k:hind(np.concatenate(CR[k]),sc[k][ce],va[ce]) for k in sc}
        if sig==0:
            pf=np.where(va>0,np.bincount(GG[0][1],GG[0][2],N),-1.); pa=hind(cr_(pf)[0],pf[ce],va[ce])[1]; best=min([k for k in sc if not k.startswith('count')],key=lambda k:HS[k][1]); info.append(dict(data=ds,map=m,weeds=Np,patches=len(okb),perfect=pa,best=best,best_area=HS[best][1],new_area=HS['count0.0'][1])); print(info[-1],round(time.time()-t0),'s',flush=True)
            if keep is not None: keep[m]=dict(sc=sc,HS=HS,best=best,pf=pf,cut=hind(cr_(pf)[0],pf[ce],va[ce])[0],nx=nx,J=J,yy=yy,xx=xx,pb=pb)
            if pa>=.5 or len(okb)<MK*K: print('left out',m); return
        def cand(k):
            s=sc[k]; v=np.sort(s[ce])[::-1]; t=np.unique(v[np.minimum((Q_*(len(v)-1)).astype(int),len(v)-1)])[::-1]
            return np.stack([np.mean([np.bincount(pi,q<t_,nb) for q in CR[k]],0) for t_ in t]),np.stack([np.bincount(cb,va[ce]*(s[ce]>=t_),nb) for t_ in t])
        simple=[f'margin{b}' for b in MG]+['mean']; C1={k:cand(k) for k in simple+[f'count{sig}']}; RU={'new map':[f'count{sig}'],'best simple rule':simple,'no margin':['margin0.0'],'10 cm margin':['margin0.1']}; RU={k:tuple(np.concatenate([C1[x][i] for x in v]) for i in (0,1)) for k,v in RU.items()}
        for sp in range(NSPL):
            p=np.random.default_rng(sp).permutation(okb)[:K]; ev=np.ones(nb,bool); ev[p]=False; tn=bn[p].sum()
            if tn<10 or bn[ev].sum()<10: continue
            for rn,(BE,AB) in RU.items():
                es=BE[:,p]; rt=es.sum(1)/tn; dv=es-rt[:,None]*bn[p][None]; se=np.sqrt(K/(K-1)*(dv**2).sum(1))/tn; up=rt+1.28*se+.5/tn; pa_=AB[:,p].sum(1); ok_=np.flatnonzero(up<=.05)
                if len(ok_): i=ok_[np.argmin(pa_[ok_])]; allr.append((ds,m,sig,rn,sp,BE[i][ev].sum()/bn[ev].sum(),AB[i][ev].sum()/bv[ev].sum(),0))
                else: allr.append((ds,m,sig,rn,sp,0.,1.,1))
KEEP={}; avg=lambda L:np.mean(L,0).astype('float32')
for p in sorted(glob.glob(PB+'/pb_*_te.npz')):
    m=os.path.basename(p)[:-4]; z=np.load(p); run('pb',m,z,avg([np.load(f'{PPB}/pred_{n}_seg_pb_{m}.npz')['weed']/255. for n in NETS]),avg([dd(np.load(f'{PPB}/pred_{n}_count_pb_{m}.npz')['dens']) for n in NETS]),z['valid'],286,10,KEEP)
# ---- example tiles, picked by rule ----
C=286+128; cand_=[]
for m,k in KEEP.items():
    nx=k['nx']; new=k['sc']['count0.0']>=k['HS']['count0.0'][0]; old=k['sc'][k['best']]>=k['HS'][k['best']][0]; pf=k['pf']>=k['cut']
    for t in np.unique(k['pb']):
        ty,tx=divmod(int(t),1000); n=(k['pb']==t).sum()
        if not 3<=n<=15: continue
        ix=(ty*10+np.arange(10))[:,None]*nx+tx*10+np.arange(10); cand_.append(dict(map=m,t=int(t),weeds=int(n),old=int(old[ix].sum()),new=int(new[ix].sum()),perfect=int(pf[ix].sum()),M=[''.join('1' if q else '0' for q in a[ix].ravel()) for a in (old,new,pf)]))
F=pd.DataFrame(cand_); F['d']=F.new-F.old; pick=[]
for m,g in F.groupby('map'): g=g.sort_values(['d','t']); pick.append(g.iloc[(len(g)-1)//2])
pick+=[F.sort_values(['d','t']).iloc[0],F.sort_values(['d','t'],ascending=[False,True]).iloc[0]]; rowsI=[]
print('\nEXAMPLES candidate tiles',len(F),'change in cells: quantiles 5/25/50/75/95',np.percentile(F.d,[5,25,50,75,95]),'less/same/more',(F.d<0).sum(),(F.d==0).sum(),(F.d>0).sum())
for i,r in enumerate(pick):
    ty,tx=divmod(r.t,1000); s_=np.s_[ty*C+64:ty*C+350,tx*C+64:tx*C+350]; z=np.load(f'{PB}/{r["map"]}.npz'); im=z['im'][s_]; lab=z['lab'][s_]; w=avg([np.load(f'{PPB}/pred_{n}_seg_pb_{r["map"]}.npz')['weed'][s_]/255. for n in NETS]); d=avg([dd(np.load(f'{PPB}/pred_{n}_count_pb_{r["map"]}.npz')['dens'][s_]) for n in NETS])
    L=np.zeros_like(im)+np.uint8([240,236,228]); L[lab==1]=(120,170,120); L[lab==2]=(213,94,0); hm=lambda a,mx:cv2.applyColorMap((np.clip(a/mx,0,1)*255).astype('uint8'),cv2.COLORMAP_VIRIDIS)[:,:,::-1]
    rowsI.append(np.hstack([im,L,hm(w,1.),hm(np.sqrt(d*(100**2)),np.sqrt(.02*100**2))])); print('EX',i,r['map'],r.t,'weeds',r.weeds,'cells old/new/perfect',r.old,r.new,r.perfect,'rule',KEEP[r['map']]['best'],*r.M,'expected weeds in tile',round(float(d.sum()),2))
for i in range(0,len(rowsI),2): cv2.imwrite(f'{OUT}/ex{i//2}.png',np.vstack(rowsI[i:i+2])[:,:,::-1])
del KEEP
D=TMP+'/wg'; zipfile.ZipFile(ZP).extractall(D); SA=json.load(open(D+'/samples.json'))['samples']; T=int(round(600*.0025/G)); C=T+128; grp={}
for x in SA:
    if 'train' not in x['tags']: grp.setdefault(x['date'],[]).append(x)
for d,L in sorted(grp.items()):   # same tile order as in p7-11 to p7-14
    L=sorted(L,key=lambda x:x['filepath']); nc=4; nr=-(-len(L)//nc); val=np.zeros((nr*C,nc*C),bool); pid=np.zeros((nr*C,nc*C),'int32'); k=0
    for i,x in enumerate(L):
        sm=cv2.imread(D+'/'+x['ground_truth_semantic']['mask_path'],-1); sm=sm if sm.ndim==2 else sm[...,0]; ins=np.zeros((600,600),'int32')
        for q in x['ground_truth']['detections']:
            if q['label']=='maize': continue
            M=np.load(io.BytesIO(zlib.decompress(base64.b64decode(q['mask']['$binary']['base64']))),allow_pickle=False)>0; bx=q['bounding_box']; x0,y0=int(round(bx[0]*600)),int(round(bx[1]*600)); h=min(M.shape[0],600-y0); w=min(M.shape[1],600-x0); k+=1; ins[y0:y0+h,x0:x0+w][M[:h,:w]]=k
        ix=np.minimum(((np.arange(T)+.5)*600/T).astype(int),599); p=ins[ix][:,ix]; l=sm[ix][:,ix]; l=np.where(l==1,1,np.where(l>1,2,0)); l=np.where((p>0)&(l==0),2,l); p=np.where(l==2,p,0); r_,c_=divmod(i,nc); s_=np.s_[r_*C+64:r_*C+64+T,c_*C+64:c_*C+64+T]; val[s_]=True; pid[s_]=p
    m=f'wg_{d}_te'; run('wg',m,dict(pid=pid),avg([np.load(f'{PWG}/pred_{n}_seg_wg_{m}.npz')['weed']/255. for n in NETS]),avg([dd(np.load(f'{PWG}/pred_{n}_count_wg_{m}.npz')['dens']) for n in NETS]),val,T,15)
A=pd.read_csv(P0+'/plants_pred.csv')
for m in dict.fromkeys(A['map']):
    z=np.load(f'{PREP}/{m}.npz'); val=fixv(m,z['valid']); pid=z['pid'].copy(); pid[~np.isin(pid,A[A['map']==m].pid.values)]=0; L=[]; assert glob.glob(f'{P1}/pred_{NETS[0]}_f*_{m}.npz') or E('P7_MK')
    for n in NETS:
        d=0
        for f in glob.glob(f'{P1}/pred_{n}_f*_{m}.npz'): d=np.maximum(d,np.load(f)['dens'])
        L.append(dd(d))
    run('cw',m,dict(pid=pid,origin=z['origin']),avg([np.load(f'{P0}/weed_{n}_{m}.npz')['weed']/255. for n in NETS]),avg(L),val,None,None)
I_=pd.DataFrame(info); I_.to_csv(OUT+'/maps.csv',index=False); print(I_.round(3).to_string()); print((I_.assign(ch=I_.new_area/I_.best_area-1).groupby('data').ch.mean()*100).round(1).to_dict(),'(check against p7-14 and p7-16, maps under 50% only there)')
R=pd.DataFrame(allr,columns=['data','map','sigma','rule','split','esc','area','all']); R.to_parquet(OUT+'/cutoff.parquet'); R['safe']=R.esc<=.05
P=R.groupby(['data','map','sigma','rule'])[['safe','esc','area','all']].mean().reset_index(); P.to_csv(OUT+'/cutoff_maps.csv',index=False)
print('\nPER MAP: goal met %, area %'); 
for v in ('safe','area'): print(v); print((P.pivot_table(index=['data','sigma','map'],columns='rule',values=v)*100).round(1).to_string())
print('\nMEAN OVER MAPS, %'); print((P.groupby(['data','sigma','rule'])[['safe','esc','area','all']].mean()*100).round(1).to_string())
print('\nRULE: change in area new map vs best simple rule (mean of map changes), range over splits, goal met difference')
for (ds,s),d in R.groupby(['data','sigma']):
    x=d.pivot_table(index=['map','split'],columns='rule',values='area'); y=P[(P.data==ds)&(P.sigma==s)].pivot(index='map',columns='rule',values='area'); f=P[(P.data==ds)&(P.sigma==s)].pivot(index='map',columns='rule',values='safe')
    for o in ('best simple rule','10 cm margin','no margin'):
        e=(y['new map']/y[o]-1)*100; b=x.groupby('split').apply(lambda q:(q['new map']/q[o]-1).mean()*100); print(ds,s,o,'change',round(e.mean(),1),'splits 2.5-97.5%',b.quantile([.025,.975]).round(1).tolist(),'per map',e.round(1).to_dict(),'goal diff',round((f['new map']-f[o]).mean()*100,1),'PASS' if e.mean()<=-10 and (f['new map']-f[o]).mean()>=-.03 else 'fail')
print('total',round(time.time()-t0),'s')
