"""Chapter 10: genetic algorithms with DEAP: Rosenbrock, TSP and selection methods."""
import random
import numpy as np
import matplotlib.pyplot as plt
from deap import base,creator,tools
from common import save

if not hasattr(creator,"FitnessMaxBD"):
    creator.create("FitnessMaxBD",base.Fitness,weights=(1.0,))
if not hasattr(creator,"IndividualBD"):
    creator.create("IndividualBD",list,fitness=creator.FitnessMaxBD)

def rosen(b):
    ints=[int("".join(map(str,b[i:i+12])),2) for i in (0,12)]
    x,y=[-2+4*n/(2**12-1) for n in ints]
    return (1-x)**2+100*(y-x*x)**2

def run_rosen(seed,method="roulette"):
    random.seed(seed)
    toolbox=base.Toolbox()
    toolbox.register("individual",tools.initRepeat,creator.IndividualBD,lambda:random.randrange(2),24)
    toolbox.register("population",tools.initRepeat,list,toolbox.individual)
    # The inverse transformation is strictly positive, so roulette can maximize it.
    toolbox.register("evaluate",lambda ind:(1/(1+rosen(ind)),))
    toolbox.register("mate",tools.cxOnePoint)
    toolbox.register("mutate",tools.mutFlipBit,indpb=.025)
    toolbox.register("select",tools.selRoulette if method=="roulette" else tools.selTournament,**({} if method=="roulette" else {"tournsize":3}))
    pop=toolbox.population(n=90)
    for ind in pop:ind.fitness.values=toolbox.evaluate(ind)
    history=[]
    for _ in range(100):
        best=min(pop,key=rosen)
        history.append(rosen(best))
        elite=creator.IndividualBD(best)
        children=list(map(toolbox.clone,toolbox.select(pop,len(pop)-1)))
        for a,b in zip(children[::2],children[1::2]):
            if random.random()<.8:toolbox.mate(a,b);del a.fitness.values,b.fitness.values
        for ind in children:
            if random.random()<.2:toolbox.mutate(ind);del ind.fitness.values
            if not ind.fitness.valid:ind.fitness.values=toolbox.evaluate(ind)
        elite.fitness.values=toolbox.evaluate(elite)
        pop=children+[elite]
    return history

def tsp(seed=1010):
    random.seed(seed)
    rng=np.random.default_rng(seed)
    coords=rng.uniform(0,10,size=(10,2))
    dist=np.linalg.norm(coords[:,None,:]-coords[None,:,:],axis=2)
    def length(route):
        return float(sum(dist[route[i],route[(i+1)%10]] for i in range(10)))
    toolbox=base.Toolbox()
    toolbox.register("individual",tools.initIterate,creator.IndividualBD,lambda:random.sample(range(10),10))
    toolbox.register("population",tools.initRepeat,list,toolbox.individual)
    toolbox.register("mate",tools.cxPartialyMatched)
    toolbox.register("mutate",tools.mutShuffleIndexes,indpb=.15)
    toolbox.register("select",tools.selTournament,tournsize=3)
    toolbox.register("evaluate",lambda ind:(1/(1+length(ind)),))
    pop=toolbox.population(n=100)
    for ind in pop:ind.fitness.values=toolbox.evaluate(ind)
    history=[]
    for _ in range(130):
        elite=toolbox.clone(max(pop,key=lambda a:a.fitness.values[0]))
        children=list(map(toolbox.clone,toolbox.select(pop,len(pop)-1)))
        for a,b in zip(children[::2],children[1::2]):
            if random.random()<.8:toolbox.mate(a,b);del a.fitness.values,b.fitness.values
        for ind in children:
            if random.random()<.2:toolbox.mutate(ind);del ind.fitness.values
            if not ind.fitness.valid:ind.fitness.values=toolbox.evaluate(ind)
        pop=children+[elite]
        history.append(min(map(length,pop)))
    best=min(pop,key=length)
    random_scores=[length(random.sample(range(10),10)) for _ in range(130*100)]
    path=coords[list(best)+[best[0]]]
    plt.plot(*path.T,"o-");save("ch10_10_2",{"ga_best":length(best),"random_best":min(random_scores),"route":list(best),"history":history})
    return length(best),min(random_scores)

def run():
    roulette=run_rosen(1010,"roulette")
    tournament=run_rosen(1010,"tournament")
    plt.semilogy(roulette,label="roulette");plt.semilogy(tournament,label="tournament");plt.legend()
    save("ch10_10_1_10_3",{"roulette_best":min(roulette),"tournament_best":min(tournament),"roulette_history":roulette,"tournament_history":tournament})
    a,b=tsp()
    return {"10.1":min(roulette),"10.2":{"ga":a,"random":b},"10.3":{"roulette":min(roulette),"tournament":min(tournament)}}
