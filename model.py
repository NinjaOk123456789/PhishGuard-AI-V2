from urllib.parse import urlsplit
import numpy as np
import torch
from torch import nn
def normalize(u):
    try:
        p=urlsplit(u); h=p.netloc
        if h.lower().startswith('www.'): h=h[4:]
        return h+p.path+('?' + p.query if p.query else '')+('#'+p.fragment if p.fragment else '')
    except ValueError: return u

def features(u):
    n=max(len(u),1)
    return [len(u),sum(c.isdigit() for c in u)/n,sum(c.isalpha() for c in u)/n,*[u.count(c) for c in '.-_/=?&%@:#'],int(u.startswith('https://')),int(u.startswith('https://www.'))]
def encode(urls):
    a=np.zeros((len(urls),128),dtype=np.int64)
    for i,u in enumerate(urls):
        b=list(u.encode('utf8')[:128]); a[i,:len(b)]=np.array(b)+1
    return a
class Net(nn.Module):
    def __init__(self,kind,d):
        super().__init__(); self.kind=kind
        if kind=='MLP': self.body=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1)); return
        self.emb=nn.Embedding(257,32,padding_idx=0)
        if kind=='CNN': self.conv=nn.Conv1d(32,64,5,padding=2); self.out=nn.Linear(64,1)
        else:
            self.rnn=nn.LSTM(32,32,batch_first=True,bidirectional=True); self.out=nn.Linear(64,1)
            if kind=='Attention': self.att=nn.Linear(64,1)
    def forward(self,x):
        if self.kind=='MLP': return self.body(x).squeeze(-1)
        mask=x.ne(0); z=self.emb(x)
        if self.kind=='CNN': z=self.conv(z.transpose(1,2)).relu().masked_fill(~mask[:,None,:],0).amax(2)
        else:
            lengths=mask.sum(1).clamp_min(1).cpu(); packed=nn.utils.rnn.pack_padded_sequence(z,lengths,batch_first=True,enforce_sorted=False); z,_=self.rnn(packed); z,_=nn.utils.rnn.pad_packed_sequence(z,batch_first=True,total_length=x.shape[1]);
            if self.kind=='Attention': z=(z*self.att(z).masked_fill(~mask[:,:,None],-1e9).softmax(1)).sum(1)
            else: z=(z*mask[:,:,None]).sum(1)/lengths.to(x.device)[:,None]
        return self.out(z).squeeze(-1)
