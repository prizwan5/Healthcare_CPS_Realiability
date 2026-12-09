"""Prepare explicitly labeled, authorized medical images; never invent labels or patient IDs."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image

def main():
 p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('output',type=Path);p.add_argument('--size',type=int,default=224);a=p.parse_args();rows=list(csv.DictReader(a.manifest.open()));required={'path','patient_id','label','split'}
 if not rows or not required.issubset(rows[0]):raise ValueError('Manifest requires path, patient_id, label, split')
 groups={};classes=sorted({r['label'] for r in rows});mapping={v:i for i,v in enumerate(classes)};images=[];labels=[];splits={k:[] for k in ('train','val','test')};seen=set();audit=[]
 for i,r in enumerate(rows):
  group=r['patient_id'].strip();split=r['split'];path=(a.manifest.parent/r['path']).resolve()
  if not group or not r['label'].strip() or split not in splits:raise ValueError(f'Invalid row {i}')
  if group in groups and groups[group]!=split:raise ValueError('Patient leakage across partitions')
  groups[group]=split;digest=hashlib.sha256(path.read_bytes()).hexdigest()
  if digest in seen:raise ValueError(f'Duplicate image bytes at row {i}; resolve manifest duplicates')
  seen.add(digest)
  if path.suffix.lower()=='.npy':
   im=np.load(path,allow_pickle=False).astype('float32');
   if im.ndim!=2 or not np.isfinite(im).all() or im.min()<0 or im.max()>1:raise ValueError('NPY must be a 2D, finite, preprocessed [0,1] array')
   im=np.asarray(Image.fromarray(im,mode='F').resize((a.size,a.size),Image.Resampling.BILINEAR),dtype='float32')
  else:
   # Inputs must already have clinically defined windowing/sequence selection. Never auto-window DICOM.
   if path.suffix.lower() not in {'.png','.jpg','.jpeg','.tif','.tiff'}:raise ValueError('Convert DICOM/NIfTI using documented clinical preprocessing before this loader')
   with Image.open(path) as src:im=np.asarray(src.convert('L').resize((a.size,a.size),Image.Resampling.BILINEAR),dtype='float32')/255
  images.append(im[None]);labels.append(mapping[r['label']]);splits[split].append(i);audit.append({'sample_id':i,'split':split,'sha256':digest})
 if any(not v for v in splits.values()):raise ValueError('Train, val, test must all be nonempty')
 if set(np.array(labels)[splits['train']])!=set(range(len(classes))):raise ValueError('All classes must occur in training')
 a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,images=np.stack(images),labels=np.array(labels,dtype='int64'),**{k:np.array(v) for k,v in splits.items()})
 a.output.with_suffix('.json').write_text(json.dumps({'label_mapping':mapping,'sample_counts':{k:len(v) for k,v in splits.items()},'patient_counts':{k:sum(v==k for v in groups.values()) for k in splits},'manifest_sha256':hashlib.sha256(a.manifest.read_bytes()).hexdigest(),'audit':audit,'size':a.size},indent=2))
if __name__=='__main__':main()
