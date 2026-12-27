# p7-10: WeedsGalore file structure only (no model, no result)
import glob,zipfile,json,os,numpy as np,cv2,collections
zp=glob.glob('/kaggle/input/**/weedsgalore.zip',recursive=True)[0]; D='/kaggle/tmp/wg'; os.makedirs(D,exist_ok=True); zipfile.ZipFile(zp).extractall(D)
c=collections.Counter(os.path.dirname(os.path.relpath(p,D)) for p in glob.glob(D+'/**/*',recursive=True) if os.path.isfile(p)); print(c)
s=json.load(open(D+'/samples.json'))['samples']; print(len(s)); print(json.dumps(s[0])[:3500]); print(open(D+'/metadata.json').read()[:3000])
print(collections.Counter((tuple(x.get('tags',[])),os.path.basename(x['filepath'])[:10]) for x in s))
for k in c:
    if k.startswith('fields') or k=='data':
        p=sorted(glob.glob(f'{D}/{k}/*'))[0]; a=cv2.imread(p,-1); print(k,os.path.basename(p),a.shape,a.dtype,np.unique(a)[:12],a.max())
print([os.path.basename(x['filepath']) for x in s if '05-25' in x['filepath']])
