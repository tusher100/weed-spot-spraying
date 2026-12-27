# p7-01 v2: prepare arrays (3.5 mm grid) + plant tables; fetch WeedsGalore
import os, sys, time, glob, zipfile, warnings, subprocess, shutil
warnings.filterwarnings('ignore'); t0=time.time()
subprocess.run([sys.executable,'-m','pip','-q','install','rasterio','geopandas','pyogrio'],check=False)
import requests, numpy as np, pandas as pd, rasterio, geopandas as gpd
from rasterio.vrt import WarpedVRT
from rasterio.transform import from_origin
from rasterio.features import rasterize
from rasterio.enums import Resampling
from scipy import ndimage as ndi
TMP=os.environ.get('P7_TMP','/kaggle/tmp'); OUT=os.environ.get('P7_OUT','/kaggle/working'); os.makedirs(TMP,exist_ok=True); os.makedirs(OUT+'/prep',exist_ok=True)
root=TMP+'/geodata'
if not os.path.isdir(root):
    for k in range(5):
        try:
            with requests.get('https://zenodo.org/api/records/24923248/files/geodata.zip/content',stream=True,timeout=120) as r:
                r.raise_for_status()
                with open(TMP+'/g.zip','wb') as o:
                    for c in r.iter_content(1<<20): o.write(c)
            zipfile.ZipFile(TMP+'/g.zip').extractall(root); break
        except Exception as e: print('retry',e)
print('download',round(time.time()-t0),'s')
G=0.0035
LOC={'train_test_220512_maize':'maize_main','train_test_220518_maize':'maize_main','train_test_220602_maize':'maize_main',
 'train_test_220512_cirsium':'cirsium','train_test_220518_cirsium':'cirsium','train_test_220516_beets':'beets_main','train_test_220601_beets':'beets_main','train_test_220608_beets':'beets_main',
 'val_beets_1':'beets_val','val_beets_2':'beets_val','val_beets_3':'beets_val','val_maize_1_1':'maize_val1','val_maize_1_2':'maize_val1','val_maize_2_1':'maize_val2','val_maize_2_2':'maize_val2'}
tif={os.path.basename(p)[:-4]:p for p in glob.glob(root+'/**/*.tif',recursive=True)}
gpk={os.path.basename(p)[:-5]:p for p in glob.glob(root+'/**/*.gpkg',recursive=True)}
def warp(p,b,idx,rs):
    W=int(round((b[2]-b[0])/G)); H=int(round((b[3]-b[1])/G)); T=from_origin(b[0],b[3],G,G)
    with rasterio.open(p) as s, WarpedVRT(s,crs=s.crs,transform=T,width=W,height=H,resampling=rs) as v: return v.read(idx),T
rows=[];summ=[]
for m,loc in LOC.items():
    if m not in tif: continue
    with rasterio.open(tif[m]) as s: b=s.bounds
    im,T=warp(tif[m],b,[1,2,3],Resampling.bilinear)
    alpha,_=warp(tif[m],b,4,Resampling.nearest); valid=alpha>0
    if m=='train_test_220601_beets' and 'train_test_220516_beets' in tif:
        a2,_=warp(tif['train_test_220516_beets'],b,4,Resampling.nearest); valid&=a2>0
    valid&=im.sum(0)>0
    H,W=valid.shape
    g=gpd.read_file(gpk[m]); g['geometry']=g.geometry.buffer(0); g=g[~g.is_empty]
    crop=g['class'].isin(['MAIZE','BEETS'])
    lab=np.zeros((H,W),'uint8')
    if (~crop).any(): lab=rasterize(((q,2) for q in g.geometry[~crop]),out=lab,transform=T,all_touched=False)
    lab=rasterize(((q,1) for q in g.geometry[crop]),out=lab,transform=T,all_touched=False)
    # crop over weed where they overlap; plants: same species pieces closer than 1 cm = one plant
    w=g[~crop].copy(); shp=[]; n=0
    for sp,gs in w.groupby('class'):
        u=gs.geometry.buffer(0.005).union_all(); parts=list(u.geoms) if u.geom_type=='MultiPolygon' else [u]
        pts=gpd.GeoDataFrame(geometry=parts,crs=g.crs)
        j=gpd.sjoin(gpd.GeoDataFrame(geometry=gs.geometry.representative_point(),crs=g.crs),pts,predicate='within')
        for k,ix in j.groupby('index_right').groups.items():
            q=gs.geometry.loc[ix].union_all(); n+=1; c=q.representative_point(); cc=q.centroid
            rows.append(dict(map=m,loc=loc,pid=n,species=sp,x=cc.x,y=cc.y,area_cm2=q.area*1e4,pieces=len(ix)))
            shp.append((q,n))
    pid=rasterize(shp,out_shape=(H,W),transform=T,all_touched=True,dtype='int32')
    np.savez_compressed(f'{OUT}/prep/{m}.npz',im=np.moveaxis(im,0,2),lab=lab,valid=valid,pid=pid,origin=np.array([b[0],b[3]]),g=G)
    hull=g.geometry.union_all().convex_hull; A=valid.sum()*G*G
    print(m,n,round(time.time()-t0),'s',flush=True)
    summ.append(dict(map=m,loc=loc,H=H,W=W,valid_m2=round(A,1),label_hull_m2=round(hull.area,1),weed_plants=n,per_m2=round(n/A,2),weed_cover_pct=round((lab[valid]==2).mean()*100,2),crop_cover_pct=round((lab[valid]==1).mean()*100,2),weeds_outside_valid=int(sum(1 for q in w.geometry.representative_point() if not valid[min(H-1,max(0,int((b[3]-q.y)/G))),min(W-1,max(0,int((q.x-b[0])/G)))]))))
P=pd.DataFrame(rows); P.to_csv(OUT+'/prep/plants.csv',index=False); S=pd.DataFrame(summ); S.to_csv(OUT+'/prep/maps.csv',index=False)
pd.set_option('display.width',250); print(S.drop(columns='loc').to_string())
print(P.groupby('map').area_cm2.describe(percentiles=[.1,.5,.9]).round(2).to_string())
print('prep done',round(time.time()-t0),'s')
if not os.environ.get('P7_TEST'):
    import matplotlib.pyplot as plt
    ms=['train_test_220512_maize','train_test_220518_maize','train_test_220516_beets','train_test_220601_beets','val_maize_1_2','val_beets_3']
    fig,ax=plt.subplots(2,6,figsize=(24,8))
    for i,m in enumerate(ms):
        z=np.load(f'{OUT}/prep/{m}.npz'); H,W=z['valid'].shape; y,x=H//2,W//2; sl=np.s_[y-285:y+285,x-285:x+285]
        a=z['im'][sl]; l=z['lab'][sl]; o=a.copy(); o[l==1]=[0,120,255]; o[l==2]=[255,0,0]
        ax[0,i].imshow(a); ax[1,i].imshow(o); ax[0,i].set_title(m+' 2 x 2 m')
    for q in ax.ravel(): q.axis('off')
    plt.tight_layout(); plt.savefig(OUT+'/check.png',dpi=60); plt.show()
    try:
        from huggingface_hub import snapshot_download, list_repo_files
        fl=list_repo_files('Voxel51/weeds-galore',repo_type='dataset'); print(len(fl),fl[:15],fl[-5:])
        d=snapshot_download('Voxel51/weeds-galore',repo_type='dataset',local_dir=TMP+'/wg')
        tot=sum(os.path.getsize(p) for p in glob.glob(d+'/**/*',recursive=True) if os.path.isfile(p)); print('WG MB',tot/1e6)
        shutil.make_archive(OUT+'/weedsgalore','zip',d)
        print(open(d+'/README.md').read()[:6000])
    except Exception as e: print('WG failed',repr(e))
print('all done',round(time.time()-t0),'s')
