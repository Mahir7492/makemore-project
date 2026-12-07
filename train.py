"""Character-level models: explicit tensor parameters and manual SGD."""
import argparse, csv, json, math, random
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)

def data():
    words = (ROOT/'data/names.txt').read_text().splitlines()
    words = sorted(set(w.strip().lower() for w in words if w.strip()))
    random.Random(42).shuffle(words)
    a,b = int(.8*len(words)), int(.9*len(words))
    chars = '.'+''.join(sorted(set(''.join(words))))
    groups = [words[:a],words[a:b],words[b:]]
    assert not (set(groups[0]) & set(groups[1]) or set(groups[0]) & set(groups[2]) or set(groups[1]) & set(groups[2]))
    sets=[]
    for group in groups:
        x,y=[],[]
        for w in group:
            ctx=[0,0,0]
            for c in w+'.':
                i=chars.index(c); x.append(ctx); y.append(i); ctx=ctx[1:]+[i]
        sets.append((torch.tensor(x),torch.tensor(y)))
    return chars,sets,[len(g) for g in groups]

class Model:
    def __init__(self,kind,v,hidden=100):
        self.kind=kind
        self.p={}
        self.buffers={}
        if kind=='bigram':
            self.p['W']=torch.randn(v,v)*.01
        else:
            self.p.update(C=torch.randn(v,10),W1=torch.randn(30,hidden)*(5/3)/math.sqrt(30),W2=torch.randn(hidden,v)*.01,b2=torch.zeros(v))
            if kind=='batchnorm':
                self.p.update(gain=torch.ones(hidden),bias=torch.zeros(hidden))
                self.buffers.update(mean=torch.zeros(hidden),var=torch.ones(hidden))
            else:
                self.p['b1']=torch.zeros(hidden)
        for p in self.p.values(): p.requires_grad_()
    def forward(self,x,training=False,diagnostics=False):
        p=self.p
        if self.kind=='bigram': return p['W'][x[:,-1]]
        h=p['C'][x].reshape(len(x),-1)@p['W1']
        if self.kind=='batchnorm':
            if training:
                mean,var=h.mean(0),h.var(0,unbiased=False)
                with torch.no_grad():
                    self.buffers['mean'].lerp_(mean,.1)
                    self.buffers['var'].lerp_(var,.1)
            else: mean,var=self.buffers['mean'],self.buffers['var']
            h=(h-mean)/torch.sqrt(var+1e-5)*p['gain']+p['bias']
        else: h=h+p['b1']
        h=h.tanh()
        logits=h@p['W2']+p['b2']
        return (logits,h) if diagnostics else logits
    @torch.no_grad()
    def sample(self,chars,n=20,seed=123):
        g=torch.Generator().manual_seed(seed)
        out=[]
        for _ in range(n):
            ctx=[0,0,0]; name=''
            for j in range(40):
                probs=self.forward(torch.tensor([ctx])).softmax(-1)
                if j==0: probs[0,0]=0
                i=torch.multinomial(probs,1,generator=g).item()
                if i==0: break
                name+=chars[i]; ctx=ctx[1:]+[i]
            out.append(name)
        return out

@torch.no_grad()
def evaluate(m,xy):
    x,y=xy
    return sum(F.cross_entropy(m.forward(a),b,reduction='sum').item() for a,b in zip(x.split(4096),y.split(4096)))/len(y)

def run(steps=20000,tracking=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if tracking:
        import mlflow
        mlflow.set_tracking_uri('sqlite:///'+str(ROOT/'mlflow.db'))
        mlflow.set_experiment('Makemore')
    chars,sets,counts=data()
    x,y=sets[0]
    rows=[]; curves={}
    (ROOT/'outputs').mkdir(exist_ok=True); (ROOT/'models').mkdir(exist_ok=True)
    for kind in ['bigram','mlp','batchnorm']:
        torch.manual_seed(42)
        m=Model(kind,len(chars))
        g=torch.Generator().manual_seed(1234)
        if tracking:
            mlflow.start_run(run_name=kind)
            mlflow.log_params(dict(model=kind,steps=steps,batch_size=64,seed=42,context=1 if kind=='bigram' else 3,learning_rate=.1,hidden=0 if kind=='bigram' else 100))
        history=[]
        for step in range(steps):
            ix=torch.randint(len(x),(64,),generator=g)
            logits=m.forward(x[ix],training=True)
            loss=F.cross_entropy(logits,y[ix])
            for p in m.p.values(): p.grad=None
            loss.backward()
            lr=.1 if step<steps*.8 else .025
            with torch.no_grad():
                for p in m.p.values(): p.sub_(lr*p.grad)
            if step%500==0 or step==steps-1:
                val=evaluate(m,sets[1]); history.append((step+1,loss.item(),val))
                if tracking: mlflow.log_metrics({'batch_loss':loss.item(),'validation_loss':val},step=step+1)
        metrics=dict(zip(['train_loss','validation_loss','test_loss'],[evaluate(m,s) for s in sets]))
        metrics['perplexity']=math.exp(metrics['test_loss'])
        row={'model':kind,**metrics,'parameters':sum(p.numel() for p in m.p.values())}
        rows.append(row); curves[kind]=history
        path=ROOT/'models'/f'{kind}.pth'
        torch.save(dict(kind=kind,chars=chars,parameters={k:v.detach() for k,v in m.p.items()},buffers=m.buffers),path)
        names=ROOT/'outputs'/f'{kind}_names.txt'; names.write_text('\n'.join(m.sample(chars,100))+'\n')
        with (ROOT/'outputs'/f'{kind}_curve.csv').open('w') as f:
            w=csv.writer(f);w.writerow(['step','batch_loss','validation_loss']);w.writerows(history)
        if kind!='bigram':
            logits,h=m.forward(x[:1024],diagnostics=True); h.retain_grad()
            F.cross_entropy(logits,y[:1024]).backward()
            fig,ax=plt.subplots(1,2,figsize=(9,3))
            ax[0].hist(h.detach().flatten().numpy(),bins=40);ax[0].set_title('Hidden activations')
            ax[1].hist(h.grad.detach().flatten().numpy(),bins=40);ax[1].set_title('Activation gradients')
            fig.tight_layout();fig.savefig(ROOT/'outputs'/f'{kind}_diagnostics.png');plt.close(fig)
        if tracking:
            mlflow.log_metrics(metrics); mlflow.log_artifact(str(path));mlflow.log_artifact(str(names));mlflow.log_artifact(str(ROOT/'outputs'/f'{kind}_curve.csv'))
            if kind!='bigram': mlflow.log_artifact(str(ROOT/'outputs'/f'{kind}_diagnostics.png'))
            mlflow.end_run()
        print(row,flush=True)
    with (ROOT/'outputs'/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (ROOT/'outputs'/'run_info.json').write_text(json.dumps(dict(steps=steps,split_counts=counts,character_examples=[len(s[1]) for s in sets],tracking=tracking,torch_version=torch.__version__),indent=2))
    fig,ax=plt.subplots(figsize=(8,4))
    for k,h in curves.items(): ax.plot([r[0] for r in h],[r[2] for r in h],label=k)
    ax.set(xlabel='SGD step',ylabel='Validation cross entropy');ax.legend();fig.tight_layout();fig.savefig(ROOT/'outputs'/'loss_curves.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));ax.bar([r['model'] for r in rows],[r['test_loss'] for r in rows],color=['#64748b','#0284c7','#14b8a6']);ax.set_ylabel('Test cross entropy');fig.tight_layout();fig.savefig(ROOT/'outputs'/'comparison.png');plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=20000);p.add_argument('--no-mlflow',action='store_true');a=p.parse_args();run(a.steps,not a.no_mlflow)
