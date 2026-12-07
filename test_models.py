import unittest, torch
from train import data, Model, ROOT
from demo import load
class Tests(unittest.TestCase):
    def test_data(self):
        chars,sets,counts=data()
        self.assertEqual(len(chars),27)
        self.assertEqual(sum(counts),29494)
        for x,y in sets: self.assertEqual(x.shape,(len(y),3))
    def test_batchnorm_inference(self):
        m=Model('batchnorm',27)
        x=torch.tensor([[0,1,2],[3,4,5]])
        m.forward(x,training=True)
        self.assertTrue(torch.allclose(m.forward(x)[0],m.forward(x[:1])[0],atol=1e-6))
        self.assertFalse(torch.allclose(m.forward(x)[0],m.forward(x)[1]))
    def test_gradients(self):
        for kind in ['bigram','mlp','batchnorm']:
            m=Model(kind,27)
            m.forward(torch.tensor([[0,1,2],[3,4,5]]),True).sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.p.values()))
    def test_checkpoints(self):
        for kind in ['bigram','mlp','batchnorm']:
            m,c=load(kind)
            names=m.sample(c,10)
            self.assertTrue(all(n and len(n)<=40 and set(n)<=set(c[1:]) for n in names))
            self.assertEqual(names,m.sample(c,10))
if __name__=='__main__': unittest.main()
