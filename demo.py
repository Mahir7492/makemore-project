import argparse, torch
from train import Model, ROOT
def load(kind):
    state=torch.load(ROOT/'models'/f'{kind}.pth',map_location='cpu',weights_only=True)
    m=Model(kind,len(state['chars']))
    m.p=state['parameters'];m.buffers=state['buffers']
    return m,state['chars']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['bigram','mlp','batchnorm'],default='batchnorm');p.add_argument('--count',type=int,default=20);p.add_argument('--seed',type=int,default=123);a=p.parse_args()
    m,chars=load(a.model);print('\n'.join(m.sample(chars,a.count,a.seed)))
