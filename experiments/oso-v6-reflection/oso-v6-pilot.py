"""Frozen-feature synthetic pilot of Osozn3 v6 feedback, not full training."""
import numpy as np
from pathlib import Path
D=128
def make_params(seed):
    rng=np.random.default_rng(seed)
    def lin(n,m):
        b=1/np.sqrt(n)
        w=rng.uniform(-b,b,(n,m)); bias=rng.uniform(-b,b,m)
        return lambda x: x@w+bias
    return [lin(n,m) for n,m in [(3*D,2*D),(2*D,D),(2*D,2*D),(2*D,D),(3,D),(2*D,1), (D,D),(D,D),(D,D),(D,D)]]
def norm(x):
    return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)
def gelu(x):
    return x*.5*(1+np.tanh(np.sqrt(2/np.pi)*(x+.044715*x**3)))
def features(x,a,weights,soul,K=5):
    l1,l2,y1,y2,ap,ag,q,k,v,o=weights
    z=np.zeros_like(x); y=z.copy(); a=np.tanh(ap(a)); conf=[]; hist=[]; mem=[]
    for _ in range(K):
        for __ in range(4):
            z=norm(z+.3*l2(gelu(l1(norm(np.concatenate([x,y,z],axis=1))))))
        g=1/(1+np.exp(-ag(np.concatenate([z,a],axis=1))))
        z=z+.3*g*a; conf.append(g)
        hist.append(z)
        if len(hist)>1:
            h=np.stack(hist,axis=1)
            s=(q(z)[:,None,:]*k(h)).sum(axis=-1)/np.sqrt(D)
            p=np.exp(s-s.max(axis=1,keepdims=True)); p/=p.sum(axis=1,keepdims=True)
            z=norm(z+o((v(h)*p[:,:,None]).sum(axis=1)))
        if soul:
            r=np.tanh(z+y)
            future=np.mean(mem[-3:],axis=0) if mem else np.zeros_like(z)
            z=z*(1+.05*np.sqrt(np.mean(conf,axis=0)))
            bond=np.tanh((x*z).mean(axis=1,keepdims=True)+(y*r).mean(axis=1,keepdims=True))
            z=z+.2*bond*(future-z)
            mem.append(np.tanh(r+.3*future))
        y=y+.4*y2(gelu(y1(norm(np.concatenate([y,z],axis=1)))))
    return y
def data(rng,n,p):
    x=rng.normal(size=(n,16))
    labels=2*(x[:,:8].sum(1)+.65*(x[:,8:12]*x[:,12:]).sum(1)>0)-1
    mask=rng.random(x.shape)>=p; obs=x*mask
    cpu=np.pad(np.c_[obs,mask],((0,0),(0,D-32)))
    auxiliary=np.c_[obs.sum(1)/16,np.abs(obs).mean(1),mask.mean(1)]
    return cpu,auxiliary,labels
def metrics(score,y):
    correct=(np.where(score>=0,1,-1)==y)
    ix=np.argsort(-np.abs(score),kind='stable')
    return np.array([100*(1-correct[ix[:int(len(ix)*c)]].mean()) for c in (.5,.8,1)])
def main():
    all_results=[]; differences=[]
    for seed in range(8):
        rng=np.random.default_rng(20261203+seed)
        train=data(rng,1500,.4)
        checks=[data(rng,1000,p) for p in (0,.4,.7)]
        weights=make_params(2026+seed)
        outcomes=[]; fa=[]
        for enabled in (False,True):
            x0=features(*train[:2],weights,enabled)
            mu=x0.mean(0); sig=x0.std(0)+1e-8
            xs=(x0-mu)/sig
            xa=np.c_[np.ones(len(xs)),xs]
            penalty=np.eye(xa.shape[1])*10; penalty[0,0]=0
            beta=np.linalg.solve(xa.T@xa+penalty,xa.T@train[2])
            evals=[]
            for x1,a1,y1 in checks:
                f=features(x1,a1,weights,enabled); fa.append(f)
                score=np.c_[np.ones(len(f)),(f-mu)/sig]@beta
                evals.append(metrics(score,y1))
            outcomes.append(evals)
        delta=np.mean(np.abs(fa[1]-fa[4])); assert delta>0
        differences.append(delta); all_results.append(outcomes)
        print('seed',seed,'masked40',np.array(outcomes)[:,1,:].round(3).tolist(),flush=True)
    a=np.asarray(all_results); diff=a[:,1]-a[:,0]
    boot=diff[np.random.default_rng(3611).integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
    import json
    result=dict(seeds=len(a), train_per_seed=1500, test_per_mask_per_seed=1000, mask=[0,40,70], coverage=[50,80,100], error_percent=a.mean(axis=0).tolist(), delta_percentage_points=diff.mean(axis=0).tolist(), ci95_percentage_points=np.quantile(boot,[.025,.975],axis=0).tolist(), mean_abs_representation_shift=float(np.mean(differences)), primary_seed_delta=diff[:,1,1].tolist())
    print(json.dumps(result,indent=2))
    Path('oso-v6-results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__': main()
