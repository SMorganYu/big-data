"""Chapter 9: GRNN vs RBF, autoregression, online perceptron."""
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import Rbf
from sklearn.linear_model import LinearRegression,Perceptron
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,accuracy_score
from common import save

def grnn_predict(x,y,query,bandwidth=.20):
    weights=np.exp(-.5*((np.asarray(query)[:,None]-x[None,:])/bandwidth)**2)
    return (weights@y)/np.maximum(weights.sum(axis=1),1e-12)

def run():
    rng=np.random.default_rng(909)
    x=np.linspace(-1,1,20);y=np.sin(np.pi*x)*np.exp(-x*x)+rng.normal(0,.035,20)
    grid=np.linspace(-1,1,250);true=np.sin(np.pi*grid)*np.exp(-grid**2)
    tic=time.perf_counter();yg=grnn_predict(x,y,grid);tg=time.perf_counter()-tic
    tic=time.perf_counter();rbf=Rbf(x,y,function="gaussian",epsilon=3,smooth=.012);yr=rbf(grid);tr=time.perf_counter()-tic
    plt.plot(grid,true,label="ground truth");plt.plot(grid,yg,label="GRNN");plt.plot(grid,yr,label="RBF");plt.scatter(x,y,s=10);plt.legend()
    results={"grnn_mse":mean_squared_error(true,yg),"rbf_mse":mean_squared_error(true,yr),"grnn_seconds":tg,"rbf_seconds":tr}
    save("ch09_9_1",results)
    t=np.arange(160)*.1
    signal=np.sin(np.pi*t)
    lag=5
    X=np.array([signal[i-lag:i][::-1] for i in range(lag,110)])
    ytrain=signal[lag:110]
    model=LinearRegression().fit(X,ytrain)
    history=list(signal[110-lag:110]);forecast=[]
    for _ in range(10):
        v=float(model.predict(np.array(history[-lag:][::-1])[None,:])[0])
        forecast.append(v);history.append(v)
    actual=signal[110:120]
    plt.plot(range(110,120),actual,label="actual");plt.plot(range(110,120),forecast,"o--",label="10-step recursive");plt.legend()
    save("ch09_9_2",{"mse_10_steps":mean_squared_error(actual,forecast),"actual":actual.tolist(),"forecast":forecast})
    X,y=make_blobs(n_samples=300,centers=[[-2,-2],[2,2]],cluster_std=1.,random_state=9)
    xt,xv,yt,yv=train_test_split(X,y,stratify=y,test_size=.3,random_state=9)
    model=Perceptron(max_iter=1,tol=None,warm_start=True,shuffle=False,random_state=9)
    errors=[]
    for epoch in range(35):
        model.fit(xt,yt)
        errors.append(int(np.sum(model.predict(xt)!=yt)))
    stable=next((i+1 for i in range(len(errors)-4) if len(set(errors[i:i+5]))==1),None)
    plt.plot(np.arange(1,36),errors,"o-");plt.xlabel("Epoch");plt.ylabel("Training errors")
    metrics={"test_accuracy":accuracy_score(yv,model.predict(xv)),"first_stable_five_epoch_window":stable,"errors":errors}
    save("ch09_9_3",metrics)
    return {"9.1":results,"9.2":float(mean_squared_error(actual,forecast)),"9.3":metrics}
