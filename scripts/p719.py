# p7-19: figures and result analysis for Paper 7 (data samples, input to output, error by weed size, what is sprayed, escape definition, cell size, training loss). No new method, no new target.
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
allr=[]; info=[]
def run(ds,m,z,w,dens,val,T,Q,im,lab,c=.1,full=True):
    Q=Q and int(round(Q*.1/c))   # T None: one large map with 2 m blocks; else tiles of T px with border B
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
    u,i_=np.unique(J.astype(np.int64)*N+cell(0.,0.),return_inverse=True); g0=(u//N,u%N,np.bincount(i_)/tot[u//N]); simple=[f'margin{b}' for b in MG]+['mean']; wt=va[ce].sum()
    def crs(k,FR): x=crit(*g0,sc[k],Np,FR); return np.where(x<0,sc[k][ce].min(),x)
    pf=np.where(va>0,np.bincount(g0[1],g0[2],N),-1.); sc['perfect']=pf; H5={}
    for FR in ((.25,.5,.75,1.) if full else (.5,)):
        CR={k:crs(k,FR) for k in simple+['count0.0','perfect']}; HS={k:hind(CR[k],sc[k][ce],va[ce]) for k in CR}; best=min(simple,key=lambda k:HS[k][1]); print('SENS',ds,m,'cell',c,'share',FR,'best',best,'area old/new/perfect',*[round(HS[k][1]*100,2) for k in (best,'count0.0','perfect')],'change',round((HS['count0.0'][1]/HS[best][1]-1)*100,1),flush=True)
        if FR==.5: H5=dict(CR=CR,HS=HS,best=best)
    if not full: return
    CR,HS,best=H5['CR'],H5['HS'],H5['best']; LV=[.01,.02,.03,.04,.05,.06,.08,.1,.12,.15,.2,.25,.3]
    ar=lambda k:[hind(CR[k],sc[k][ce],va[ce],a)[1] for a in LV]; o_=np.min([ar(k) for k in simple],0); print('CURVE',ds,m,'old',(o_*100).round(1).tolist(),'new',(np.array(ar('count0.0'))*100).round(1).tolist(),'perfect',(np.array(ar('perfect'))*100).round(1).tolist())
    cm2=tot*G*G*1e4; bn_=np.digitize(cm2,[1,2,4,8,16,64]); esc={h:CR[k]<HS[k][0] for h,k in (('old',best),('new','count0.0'))}
    print('SIZE',ds,m,'n',np.bincount(bn_,minlength=7).tolist(),'esc old',np.bincount(bn_,esc['old'],7).astype(int).tolist(),'esc new',np.bincount(bn_,esc['new'],7).astype(int).tolist())
    lc=lambda v:np.bincount(si,blk(((lab==v)&val).astype('float32'),np.max).ravel(),N)>0; hw,hc=lc(2),lc(1)
    for h,k in (('old',best),('new','count0.0')):
        q=np.zeros(N,bool); q[ce]=sc[k][ce]>=HS[k][0]; print('SPRAYED',ds,m,h,'cells',int(q.sum()),'with weed',int((q&hw).sum()),'crop, no weed',int((q&hc&~hw).sum()),'soil only',int((q&~hc&~hw).sum()),'| weed cells left',int((~q&hw&(va>0)).sum()))
    if T is not None:
        E_=sc['count0.0']*cnt; pr=np.bincount(cb,E_[ce],nb); tr=np.bincount(pi,minlength=nb); b_=np.digitize(tr,[1,2,3,5,8,12,20,35,60]); print('COUNT',ds,m,'tiles',np.bincount(b_,minlength=10).tolist(),'true',(np.bincount(b_,tr,10)/np.maximum(np.bincount(b_,minlength=10),1)).round(2).tolist(),'pred',(np.bincount(b_,pr,10)/np.maximum(np.bincount(b_,minlength=10),1)).round(2).tolist(),'r',round(float(np.corrcoef(pr,tr)[0,1]),3))
    # one square metre per map for the figures: the window with the median number of weeds among windows with at least 5 weeds
    wn=[]
    if T is None:
        for a in range(0,ny-10,5):
            for b in range(0,nx-10,5):
                y0,x0=int(round(a*c/G)),int(round(b*c/G))
                if y0+286<=H and x0+286<=W and val[y0:y0+286:8,x0:x0+286:8].all(): wn.append((a,b,y0,x0))
    else:
        for a in range(nty):
            for b in range(ntx):
                y0,x0=a*C+B,b*C+B
                if val[y0:y0+286,x0:x0+286].all(): wn.append((a*Q,b*Q,y0,x0))
    nw=np.array([len(np.unique(pid[y0:y0+286,x0:x0+286]))-1 for _,_,y0,x0 in wn]); ok=np.flatnonzero(nw>=5); ok=ok if len(ok) else np.arange(len(nw)); t_=ok[np.argsort(nw[ok],kind='stable')[(len(ok)-1)//2]]; a,b,y0,x0=wn[t_]; s_=np.s_[y0:y0+286,x0:x0+286]
    L=np.zeros((286,286,3),'uint8')+np.uint8([240,236,228]); L[lab[s_]==1]=(120,170,120); L[lab[s_]==2]=(213,94,0); hm=lambda q,mx:cv2.applyColorMap((np.clip(q/mx,0,1)*255).astype('uint8'),cv2.COLORMAP_VIRIDIS)[:,:,::-1]
    row=[im[s_],L,hm(w[s_],1.),hm(np.sqrt(dens[s_]*1e4),np.sqrt(200.))]; ix=(a+np.arange(10))[:,None]*nx+b+np.arange(10)
    for h,k in (('old',best),('new','count0.0')):
        bad=np.isin(pid[s_],u0[esc[h]]); L2=L.copy(); L2[lab[s_]==2]=(30,30,30); L2[bad&(pid[s_]>0)]=(230,0,120); row.append(L2)
    TILES[m]=np.hstack(row); print('TILE',m,'weeds',int(nw[t_]),'rule',best,'old',''.join('1' if q else '0' for q in (sc[best][ix]>=HS[best][0]).ravel()),'new',''.join('1' if q else '0' for q in (sc['count0.0'][ix]>=HS['count0.0'][0]).ravel()),'score*100',(sc['count0.0'][ix]*cnt[ix]*100).round(0).astype(int).ravel().tolist())
TILES={}
KEEP={}; avg=lambda L:np.mean(L,0).astype('float32')
for p in sorted(glob.glob(PB+'/pb_*_te.npz')):
    m=os.path.basename(p)[:-4]; z=np.load(p); [run('pb',m,z,avg([np.load(f'{PPB}/pred_{n}_seg_pb_{m}.npz')['weed']/255. for n in NETS]),avg([dd(np.load(f'{PPB}/pred_{n}_count_pb_{m}.npz')['dens']) for n in NETS]),z['valid'],286,10,z['im'],z['lab'],c_,c_==.1) for c_ in (.1,.05,.25)]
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
        ix=np.minimum(((np.arange(T)+.5)*600/T).astype(int),599); p=ins[ix][:,ix]; l=sm[ix][:,ix]; l=np.where(l==1,1,np.where(l>1,2,0)); l=np.where((p>0)&(l==0),2,l); p=np.where(l==2,p,0); r_,c_=divmod(i,nc); s_=np.s_[r_*C+64:r_*C+64+T,c_*C+64:c_*C+64+T]; val[s_]=True; pid[s_]=p; I6=cv2.imread(D+'/'+x['filepath'])[:,:,::-1]; IM[s_]=cv2.resize(I6,(T,T),interpolation=cv2.INTER_AREA); LB[s_]=l
    m=f'wg_{d}_te'; [run('wg',m,dict(pid=pid),avg([np.load(f'{PWG}/pred_{n}_seg_wg_{m}.npz')['weed']/255. for n in NETS]),avg([dd(np.load(f'{PWG}/pred_{n}_count_wg_{m}.npz')['dens']) for n in NETS]),val,T,15,IM,LB,c_,c_==.1) for c_ in (.1,.05,.25)]
A=pd.read_csv(P0+'/plants_pred.csv')
for m in dict.fromkeys(A['map']):
    z=np.load(f'{PREP}/{m}.npz'); val=fixv(m,z['valid']); pid=z['pid'].copy(); pid[~np.isin(pid,A[A['map']==m].pid.values)]=0; L=[]; assert glob.glob(f'{P1}/pred_{NETS[0]}_f*_{m}.npz') or E('P7_MK')
    for n in NETS:
        d=0
        for f in glob.glob(f'{P1}/pred_{n}_f*_{m}.npz'): d=np.maximum(d,np.load(f)['dens'])
        L.append(dd(d))
    [run('cw',m,dict(pid=pid,origin=z['origin']),avg([np.load(f'{P0}/weed_{n}_{m}.npz')['weed']/255. for n in NETS]),avg(L),val,None,None,z['im'],z['lab'],c_,c_==.1) for c_ in (.1,.05,.25)]
KY=list(TILES)
for i in range(0,len(KY),2): cv2.imwrite(f'{OUT}/t{i//2:02d}.png',np.vstack([TILES[k] for k in KY[i:i+2]])[:,:,::-1]); print('PNG',f't{i//2:02d}.png',KY[i:i+2])
for p in sorted(glob.glob(PPB+'/log_*_pb.txt')): print('LOSS',os.path.basename(p)[4:-4],[l.split()[1:3] for l in open(p).read().splitlines() if len(l.split())==5 and l.split()[1].isdigit()])
print('total',round(time.time()-t0),'s')
