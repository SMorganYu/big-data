"""Chapter 13: high-dimensional noise, spurious correlations, aggregated attributes."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB,BernoulliNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from common import save

def run():
    rng=np.random.default_rng(1313)
    n=100;d=1000
    X=rng.normal(size=(n,d))
    y=(X[:,0]+.8*X[:,1]+rng.normal(size=n)*.6>0).astype(int)
    xt,xv,yt,yv=train_test_split(X,y,test_size=.4,stratify=y,random_state=13)
    scores={}
    for m in [2,40,200,1000]:
        clf=LogisticRegression(C=1.,max_iter=900).fit(xt[:,:m],yt)
        scores[str(m)]=accuracy_score(yv,clf.predict(xv[:,:m]))
    plt.plot([2,40,200,1000],list(scores.values()),"o-");plt.xscale("log");plt.xlabel("Number of features");plt.ylabel("Accuracy")
    save("ch13_13_1",scores)
    # Repeated independent experiments, preventing cherry-picking a single dataset.
    maxima={}
    for dim in [100,500,1000]:
        vals=[]
        for rep in range(160):
            data=rng.normal(size=(100,dim))
            centered=data-data.mean(axis=0)
            norm=np.sqrt(np.sum(centered*centered,axis=0))
            corr=(centered[:,0]@centered[:,1:])/(norm[0]*norm[1:])
            vals.append(float(np.max(np.abs(corr))))
        maxima[str(dim)]=vals
        plt.hist(vals,bins=25,alpha=.45,label=f"d={dim}")
    plt.legend();plt.xlabel("Maximum absolute sample correlation")
    save("ch13_13_2",{"mean_max_abs_correlation":{k:float(np.mean(v)) for k,v in maxima.items()},"distributions":maxima})
    n=1200
    Z=rng.normal(size=(n,20))
    target=(Z[:,0]+Z[:,1]-.5*Z[:,2]+rng.normal(size=n)*.7>0).astype(int)
    a,b,ya,yb=train_test_split(Z,target,test_size=.3,stratify=target,random_state=13)
    g=GaussianNB().fit(a,ya)
    threshold=np.median(a,axis=0) # fit only on training data
    ba=(a>threshold).astype(int);bb=(b>threshold).astype(int)
    bn=BernoulliNB().fit(ba,ya)
    # Compare Gaussian on original scale, Bernoulli on thresholded predicates.
    result={"gaussian_original_accuracy":accuracy_score(yb,g.predict(b)),"bernoulli_aggregated_accuracy":accuracy_score(yb,bn.predict(bb)),"training_thresholds":threshold.tolist()}
    plt.bar(["Gaussian original","Bernoulli binary"],[result["gaussian_original_accuracy"],result["bernoulli_aggregated_accuracy"]]);plt.ylim(0,1)
    save("ch13_13_3",result)
    return {"13.1":scores,"13.2":"160 replicates / dimension","13.3":result}
