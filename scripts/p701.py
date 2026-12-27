# p7-01: download and inspect CognitiveWeeding (doi:10.5281/zenodo.24923248, CC BY 4.0)
import subprocess, sys, os, time, json, glob, re, warnings
warnings.filterwarnings('ignore')
t0=time.time()
subprocess.run([sys.executable,'-m','pip','-q','install','rasterio','geopandas','pyogrio'],check=False)
import requests, numpy as np, pandas as pd
os.makedirs('/kaggle/tmp',exist_ok=True)
rec=requests.get('https://zenodo.org/api/records/24923248',timeout=60).json()
print(rec['metadata']['title'],'| licence',rec['metadata'].get('license'))
for f in rec['files']: print(f['key'],round(f['size']/1e6,1),'MB',f['checksum'])
f=[f for f in rec['files'] if f['key']=='geodata.zip'][0]
with requests.get(f['links']['self'],stream=True,timeout=120) as r:
    r.raise_for_status()
    with open('/kaggle/tmp/geodata.zip','wb') as o:
        for c in r.iter_content(1<<20): o.write(c)
import hashlib
print('md5 ok:',hashlib.md5(open('/kaggle/tmp/geodata.zip','rb').read()).hexdigest() in f['checksum'])
import zipfile
z=zipfile.ZipFile('/kaggle/tmp/geodata.zip'); root='/kaggle/tmp/geodata'; z.extractall(root)
files=sorted(p for p in glob.glob(root+'/**/*',recursive=True) if os.path.isfile(p))
print(len(files),'files')
for p in files: print(p[len(root)+1:],round(os.path.getsize(p)/1e6,2))
import rasterio, geopandas as gpd
print('\n=== RASTERS ===')
R={}
for p in files:
    if p.lower().endswith(('.tif','.tiff')):
        with rasterio.open(p) as s:
            a=s.read(1,out_shape=(1,max(1,s.height//8),max(1,s.width//8)))
            R[p]=s.bounds
            print(p[len(root)+1:],s.count,s.dtypes[0],s.width,s.height,'res',round(s.res[0]*1000,2),'mm',s.crs,'nodata',s.nodata,'valid%',round((a>0).mean()*100,1),'bounds',[round(v,1) for v in s.bounds])
print('\n=== VECTORS ===')
for p in files:
    if p.lower().endswith(('.shp','.gpkg','.geojson')):
        try:
            g=gpd.read_file(p)
        except Exception as e:
            print(p,e); continue
        print('\n',p[len(root)+1:],len(g),g.crs,list(g.columns),'bounds',[round(v,1) for v in g.total_bounds])
        print('  geom',g.geom_type.value_counts().to_dict(),'invalid',int((~g.is_valid).sum()),'area cm2 q10/50/90',np.round(np.nanpercentile(g.area*1e4,[10,50,90]),2))
        for c in g.columns:
            if c!='geometry' and g[c].nunique()<25: print('  ',c,g[c].value_counts(dropna=False).to_dict())
print('done',round(time.time()-t0),'s')
