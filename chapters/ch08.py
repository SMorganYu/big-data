"""Chapter 8: manual perceptron, Fisher LDA, nonlinear regression."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,mean_squared_error
from common import save

def train_perceptron(X,y,epochs=30,lr=.1):
    w=np.zeros(X.shape[1]);b=0.;snapshots=[];errors=[]
    labels=np.where(y==1,1,-1)
    for epoch in range(epochs):
        count=0
        for xi,yi in zip(X,labels):
            if yi*(xi@w+b)<=0:
                w+=lr*yi*xi;b+=lr*yi;count+=1
        errors.append(count)
        if epoch in [0,1,4,9,29]:snapshots.append((epoch,w.copy(),b))
    return w,b,snapshots,errors

def run():
    X,y=make_blobs(n_samples=320,centers=[[-2,-2],[2,2]],cluster_std=1.2,random_state=808)
    xt,xv,yt,yv=train_test_split(X,y,stratify=y,test_size=.3,random_state=8)
    w,b,snaps,errors=train_perceptron(xt,yt)
    lda=LinearDiscriminantAnalysis().fit(xt,yt)
    xs=np.linspace(-6,6,200)
    plt.scatter(*xt.T,c=yt,s=10)
    for epoch,ww,bb in snaps:
        if abs(ww[1])>1e-9:plt.plot(xs,-(ww[0]*xs+bb)/ww[1],label=f"epoch {epoch+1}")
    lw=lda.coef_[0];lb=lda.intercept_[0]
    plt.plot(xs,-(lw[0]*xs+lb)/lw[1],c="black",ls="--",label="Fisher LDA");plt.ylim(-7,7);plt.legend(fontsize=7)
    metrics={"perceptron":accuracy_score(yv,((xv@w+b)>0).astype(int)),"fisher_lda":accuracy_score(yv,lda.predict(xv)),"updates_by_epoch":errors}
    save("ch08_8_1_8_2",metrics)
    rng=np.random.default_rng(808);x=np.sort(rng.uniform(-2,2,90))
    f=lambda z:np.sin(z)*np.exp(-z*z)
    yt=f(x)+rng.normal(0,.065,len(x))
    xtrain,xtest,ytrain,ytest=train_test_split(x[:,None],yt,test_size=.3,random_state=8)
    report={}
    for units in [(4,4),(12,12),(40,40)]:
        net=MLPRegressor(hidden_layer_sizes=units,solver="lbfgs",alpha=1e-4,max_iter=700,random_state=8).fit(xtrain,ytrain)
        key=str(units)
        report[key]={"train_mse":mean_squared_error(ytrain,net.predict(xtrain)),"test_mse":mean_squared_error(ytest,net.predict(xtest))}
        grid=np.linspace(-2,2,300)
        plt.plot(grid,net.predict(grid[:,None]),label=key)
    plt.plot(grid,f(grid),c="black",ls="--",label="true");plt.scatter(x,yt,s=8);plt.legend()
    save("ch08_8_3",report)
    return {"8.1-8.2":metrics,"8.3":report}
