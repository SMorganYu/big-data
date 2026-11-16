"""Chapter 1: tasks 1.1–1.3."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from common import save

def run():
    rng = np.random.default_rng(101)
    a = rng.multivariate_normal([-1,-1], [[1,.3],[.3,1.5]],200)
    b = rng.multivariate_normal([2,2], [[1.2,-.2],[-.2,.6]],200)
    X = np.vstack([a,b]); y = np.r_[np.zeros(200),np.ones(200)]
    xt,xv,yt,yv = train_test_split(X,y,stratify=y,test_size=.3,random_state=101)
    model = SVC(kernel="linear").fit(xt,yt)
    xx=np.linspace(X[:,0].min(),X[:,0].max(),200)
    plt.scatter(*X.T,c=y,cmap="coolwarm",s=12)
    w=model.coef_[0]; plt.plot(xx,-(w[0]*xx+model.intercept_[0])/w[1],c="black")
    acc=accuracy_score(yv,model.predict(xv)); save("ch01_1_1",{"test_accuracy":acc})
    # 1.2: ten independent bootstrap decision trees (majority voting).
    X2,y2=make_moons(n_samples=600,noise=.3,random_state=102)
    xt,xv,yt,yv=train_test_split(X2,y2,stratify=y2,test_size=.35,random_state=102)
    single=DecisionTreeClassifier(random_state=102).fit(xt,yt)
    trees=[]
    for i in range(10):
        ix=rng.integers(0,len(xt),len(xt))
        trees.append(DecisionTreeClassifier(random_state=i).fit(xt[ix],yt[ix]))
    votes=np.array([t.predict(xv) for t in trees])
    pred=(votes.mean(axis=0)>=.5).astype(int)
    acc_single=accuracy_score(yv,single.predict(xv)); acc_bag=accuracy_score(yv,pred)
    plt.bar(["Single tree","10-tree bagging"],[acc_single,acc_bag]);plt.ylim(0,1)
    save("ch01_1_2",{"single_accuracy":acc_single,"bagging_accuracy":acc_bag})
    # 1.3: underfit, proper fit and overfit.
    x=np.sort(rng.uniform(-1,1,35))
    target=lambda z: np.sin(2.5*np.pi*z)
    noisy=target(x)+rng.normal(0,.25,len(x))
    grid=np.linspace(-1,1,300); test=target(grid)
    train_errors=[];test_errors=[]
    for degree in [1,3,10]:
        p=PolynomialFeatures(degree=degree,include_bias=False)
        reg=LinearRegression().fit(p.fit_transform(x[:,None]),noisy)
        train_errors.append(mean_squared_error(noisy,reg.predict(p.transform(x[:,None]))))
        test_errors.append(mean_squared_error(test,reg.predict(p.transform(grid[:,None]))))
    plt.plot([1,3,10],train_errors,"o-",label="train");plt.plot([1,3,10],test_errors,"o-",label="test")
    plt.xlabel("Polynomial degree");plt.ylabel("MSE");plt.legend()
    save("ch01_1_3",{"degrees":[1,3,10],"train_mse":train_errors,"test_mse":test_errors})
    return {"1.1":acc,"1.2":acc_bag,"1.3":test_errors}
