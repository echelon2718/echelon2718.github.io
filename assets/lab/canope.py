"""A finite illustration of Theorem 2, then an independent order test."""
import torch

def views(n,d):
    c = torch.randint(0,2,(n,1)).float()
    u = torch.randn(n,d)
    def view():
        return torch.cat([c,u,torch.randn(n,1)],1)
    def encode(x):
        return x[:,1:-1]
    return c,encode(view()),encode(view())

def order_test():
    x = torch.eye(2)
    y = x.flip(0)
    cos = torch.nn.functional.cosine_similarity
    return cos(x.mean(0),y.mean(0),dim=0),cos(x,y,dim=1).mean()

if __name__=='__main__':
    torch.manual_seed(4)
    torch.set_num_threads(1)
    c,z,w = views(20000,8)
    assert torch.equal(z,w)
    print("agreement MSE",(z-w).square().mean().item())
    print("covariance eigenvalues",torch.linalg.eigvalsh(z.T.cov()))
    tr = slice(0,10000)
    X = torch.cat([z,torch.ones_like(c)],1)
    coef = torch.linalg.lstsq(X[tr],2*c[tr]-1).solution
    pred = X[10000:]@coef>0
    print("test accuracy",(pred==c[10000:]).float().mean().item())
    print("pooled, aligned",order_test())
