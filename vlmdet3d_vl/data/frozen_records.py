"""Random-access index for a frozen-record annotation file (pre-sampled training records)."""
import hashlib,json,os
from pathlib import Path
import numpy as np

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
 def __init__(self,path):
  self.path=Path(path).resolve();self.metadata=header(self.path)
  self.receipt=json.loads(Path(str(self.path)+'.index.json').read_text());s=self.path.stat()
  if s.st_size!=self.receipt['size'] or s.st_mtime_ns!=self.receipt['mtime_ns']:raise ValueError('Annotations changed after indexing')
  self.index=np.load(str(self.path)+'.index.npy',mmap_mode='r',allow_pickle=False)
  if tuple(self.index.shape)!=(self.receipt['records'],3) or self.index[-1,2]!=self.metadata['epoch_samples']:raise ValueError('Index shape/count mismatch')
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
