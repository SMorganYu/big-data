"""Chapter 11: Takagi-Sugeno ANFIS analogue, GA-trained NN, rules vs MLP."""
import random
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor,MLPClassifier
from sklearn.metrics import mean_squared_error,accuracy_score
from deap import base,creator,tools
from common import save

def anfis_design(x,centers,sigma):
    """Gaussian membership; normalized rule firing; first-order Sugeno consequents."""
    firing=np.exp(-.5*((x[:,None]-centers[None,:])/sigma)**2)
    firing/=np.maximum(firing.sum(axis=1,keepdims=True),1e-12)
    return np.column_stack([firing,firing*x[:,None]])

def fit_anfis(x,y,rules=4):
    centers=np.linspace(x.min(),x.max(),rules)
    sigma=(x.max()-x.min())/(rules-1)
    phi=anfis_design(x,centers,sigma)
    weights=np.linalg.lstsq(phi,y,rcond=None)[0]
    return lambda z:anfis_design(np.asarray(z),centers,sigma)@weights

def nn_output(weights,X):
    arr=np.asarray(weights)
    W1=arr[:8].reshape(2,4);b1=arr[8:12]
    W2=arr[12:16];b2=arr[16]
    return np.tanh(X@W1+b1)@W2+b2

def run():
    rng=np.random.default_rng(1111)
    x=np.sort(rng.uniform(-2,2,100))
    func=lambda a:np.sin(2*a)*np.exp(-.3*a*a)
    y=func(x)+rng.normal(0,.055,len(x))
    train,test=train_test_split(np.arange(len(x)),test_size=.3,random_state=11)
    fuzzy=fit_anfis(x[train],y[train],rules=5)
    nn=MLPRegressor(hidden_layer_sizes=(5,),solver="lbfgs",max_iter=800,random_state=11).fit(x[train,None],y[train])
    grid=np.linspace(-2,2,300)
    plt.plot(grid,func(grid),label="true");plt.plot(grid,fuzzy(grid),label="Sugeno");plt.plot(grid,nn.predict(grid[:,None]),label="MLP");plt.legend()
    report={"anfis_test_mse":mean_squared_error(y[test],fuzzy(x[test])),"mlp_test_mse":mean_squared_error(y[test],nn.predict(x[test,None]))}
    save("ch11_11_1",report)
    X,yy=make_moons(n_samples=220,noise=.15,random_state=11)
    xt,xv,yt,yv=train_test_split(X,yy,test_size=.3,stratify=yy,random_state=11)
    random.seed(1111)
    if not hasattr(creator,"FitNeuroBD"):creator.create("FitNeuroBD",base.Fitness,weights=(1.,))
    if not hasattr(creator,"IndNeuroBD"):creator.create("IndNeuroBD",list,fitness=creator.FitNeuroBD)
    box=base.Toolbox()
    box.register("individual",tools.initRepeat,creator.IndNeuroBD,lambda:random.uniform(-3,3),17)
    box.register("population",tools.initRepeat,list,box.individual)
    box.register("evaluate",lambda ind:(1/(1+np.mean((nn_output(ind,xt)-yt)**2)),))
    box.register("mate",tools.cxBlend,alpha=.4)
    box.register("mutate",tools.mutGaussian,mu=0,sigma=.3,indpb=.16)
    box.register("select",tools.selTournament,tournsize=3)
    pop=box.population(n=75)
    for ind in pop:ind.fitness.values=box.evaluate(ind)
    history=[]
    for _ in range(90):
        elite=box.clone(max(pop,key=lambda ind:ind.fitness.values[0]))
        new=list(map(box.clone,box.select(pop,len(pop)-1)))
        for a,b in zip(new[::2],new[1::2]):
            if random.random()<.75:box.mate(a,b);del a.fitness.values,b.fitness.values
        for ind in new:
            if random.random()<.3:box.mutate(ind);del ind.fitness.values
            if not ind.fitness.valid:ind.fitness.values=box.evaluate(ind)
        pop=new+[elite];history.append(max(v.fitness.values[0] for v in pop))
    best=max(pop,key=lambda ind:ind.fitness.values[0])
    ga_accuracy=accuracy_score(yv,(nn_output(best,xv)>.5).astype(int))
    # L-BFGS converges more reliably on this small training set than the default Adam.
    mlp=MLPClassifier(hidden_layer_sizes=(4,),solver="lbfgs",max_iter=1100,max_fun=30000,random_state=11).fit(xt,yt)
    plt.plot(history);plt.xlabel("Generation");plt.ylabel("Fitness")
    ga_result={"GA_accuracy":ga_accuracy,"backprop_accuracy":accuracy_score(yv,mlp.predict(xv))}
    save("ch11_11_2",ga_result)
    # Transparent diagnostic rules for a synthetic 6-signal threshold problem.
    U=rng.integers(0,2,size=(650,6))
    risk=((U[:,0]&U[:,1])|(U[:,2]&U[:,3])|(U[:,4]&U[:,5])).astype(int)
    a,b,ya,yb=train_test_split(U,risk,test_size=.3,stratify=risk,random_state=11)
    def infer(z):return int((z[0] and z[1]) or (z[2] and z[3]) or (z[4] and z[5]))
    expert=np.array([infer(row) for row in b])
    net=MLPClassifier(hidden_layer_sizes=(8,8),max_iter=900,random_state=11).fit(a,ya)
    metrics={"expert_accuracy":accuracy_score(yb,expert),"mlp_accuracy":accuracy_score(yb,net.predict(b)),"rules_count":3}
    plt.bar(["Rules","MLP"],[metrics["expert_accuracy"],metrics["mlp_accuracy"]]);plt.ylim(0,1)
    save("ch11_11_3",metrics)
    return {"11.1":report,"11.2":ga_result,"11.3":metrics}
