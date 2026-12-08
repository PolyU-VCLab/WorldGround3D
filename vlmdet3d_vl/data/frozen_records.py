"""Random-access index for a frozen-record annotation file (pre-sampled training records)."""
import hashlib,json,os
from pathlib import Path
import numpy as np

def resolve_indexed_path(path):
    path = Path(path).expanduser()
    # A Hub snapshot keeps the index beside the annotation symlink.
    if path.is_symlink() and Path(f'{path}.index.json').is_file():
        return path.parent.resolve() / path.name
    return path.resolve()


def read_index(path, metadata):
    receipt = json.loads(Path(f'{path}.index.json').read_text())
    if path.stat().st_size != receipt['size']:
        raise ValueError('Annotations changed after indexing')
    index = np.load(f'{path}.index.npy', mmap_mode='r', allow_pickle=False)
    if index.shape != (receipt['records'], 3) or len(index) == 0:
        raise ValueError('Index shape/count mismatch')
    if index[-1, 2] != receipt['epoch_samples'] or receipt['epoch_samples'] != metadata['epoch_samples']:
        raise ValueError('Index epoch count mismatch')
    return receipt, index


def header(path):
 with open(path,'rb') as f:line=f.readline()
 prefix=b'{"metadata":';suffix=b',"records":[\n'
 if not line.startswith(prefix) or not line.endswith(suffix):return None
 meta=json.loads(line[len(prefix):-len(suffix)])
 if meta.get('schema')!='groundverse3d_posttrain_annotations_v1':raise ValueError('Unknown frozen-record schema')
 return meta

def build_index(path):
 path=Path(path).resolve();meta=header(path)
 if meta is None:raise ValueError('Not a frozen-record file')
 offsets=[];ends=[];lengths=[];samples=0;h=hashlib.sha256();counts={};first={}
 with path.open('rb') as f:
  line=f.readline();h.update(line)
  while True:
   pos=f.tell();line=f.readline()
   if not line:break
   h.update(line)
   if not line.startswith(b'{'):continue
   prefix=line.split(b',"record":',1)[0]
   item=json.loads(prefix+b'}');repeat=item['repeat']
   if type(repeat)!=int or repeat<1:raise ValueError('Invalid repeat')
   if item['source'] in ('object365','openimages_v6') or item['split']=='test':raise ValueError('Excluded source/split')
   if repeat!=item['replay_repeat']+item['focused_repeat']:raise ValueError('Repeat mismatch')
   key=(item['source'],item['split'],item['task']);first.setdefault('|'.join(key),samples)
   samples+=repeat;offsets.append(pos);lengths.append(len(line));ends.append(samples)
   counts['|'.join(key)]=counts.get('|'.join(key),0)+repeat
 if samples!=meta['epoch_samples']:raise ValueError('Epoch count mismatch')
 index=np.array([offsets,lengths,ends],dtype=np.int64).T
 tmp=str(path)+'.index.tmp.npy';np.save(tmp,index);os.replace(tmp,str(path)+'.index.npy')
 stat=path.stat();receipt=dict(schema='posttrain_annotation_index',annotation_sha256=h.hexdigest(),size=stat.st_size,mtime_ns=stat.st_mtime_ns,records=len(index),epoch_samples=samples,counts=counts,first_rows=first)
 tmp=str(path)+'.index.tmp.json';Path(tmp).write_text(json.dumps(receipt,indent=2)+'\n');os.replace(tmp,str(path)+'.index.json')
 return receipt

class AnnotationStore:
 @classmethod
 def from_recipe(cls, recipe, data_root):
    """Open the published annotations and verify a named recipe against their index."""
    if recipe.get('sampling_mode') != 'frozen':
        return cls(recipe['_path'])
    store = cls(Path(data_root) / recipe['annotations'])
    if store.receipt['annotation_sha256'] != recipe['annotation_sha256']:
        raise ValueError('Frozen recipe annotation SHA-256 differs from the published index')
    if store.metadata['package_sha256'] != recipe['package_sha256']:
        raise ValueError('Frozen recipe and annotations refer to different data packages')
    if store.receipt['counts'] != recipe['_counts'] or len(store) != recipe['epoch_samples']:
        raise ValueError('Frozen recipe task counts differ from the annotation index')
    budget = recipe['budget']
    if (store.metadata['global_batch_size'], store.metadata['steps']) != (budget['global_batch'], budget['steps']):
        raise ValueError('Frozen recipe training budget differs from the annotations')
    return store

 def __init__(self,path):
  self.path = resolve_indexed_path(path)
  self.metadata = header(self.path)
  if self.metadata is None:
      raise ValueError(f'Expected frozen annotations at {self.path}')
  self.receipt, self.index = read_index(self.path, self.metadata)
  self._file=None;self._pid=None
 def __len__(self):return self.metadata['epoch_samples']
 def __getitem__(self,row):
  if not 0<=row<len(self):raise IndexError(row)
  if self._pid!=os.getpid():
   if self._file is not None:self._file.close()
   self._file=self.path.open('rb');self._pid=os.getpid()
  i=int(np.searchsorted(self.index[:,2],row,side='right'));offset,length,end=map(int,self.index[i])
  self._file.seek(offset);item=json.loads(self._file.read(length).rstrip().removesuffix(b','))
  return item
 def __getstate__(self):
  state=self.__dict__.copy();state['_file']=None;state['_pid']=None;return state
