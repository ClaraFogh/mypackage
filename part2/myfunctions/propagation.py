import numpy as np
import matplotlib.pyplot as plt
from collections.abc import Callable
import numpy.typing
import typing

Distribution = (tuple[typing.Literal["constant"],float] 
                | tuple[typing.Literal["normal"],float,float] 
                | tuple[typing.Literal["poisson"],float]
                | tuple[typing.Literal["emperical"],numpy.typing.ArrayLike])

def mc_propagation(rng: np.random.Generator, data_input: list[Distribution], func: Callable[...,float], n_samples: int, write: bool = False) -> tuple[float,float]:

    samples_list = []

    for dist_type, *params in data_input:
        
        if dist_type == "constant":
            samples = np.full(n_samples,*params)
            samples_list.append(samples)

        elif dist_type == "normal":
            samples = rng.normal(*params,n_samples)
            samples_list.append(samples)
            
        elif dist_type == "poisson":
            samples = rng.poisson(*params,n_samples)
            samples_list.append(samples)

        elif dist_type == "empirical":
            samples = rng.choice(*params,n_samples)
            samples_list.append(samples)
        else:
            raise ValueError(f"Unknown distribution type: {dist_type}")

    samples_array = np.array(samples_list)
    
    func_results = []

    for values in zip(*samples_array):
        result = func(*values)
        func_results.append(result)

    print(np.array(func_results))

    results_mean = np.mean(func_results)
    results_std = np.std(func_results)

    if write:
        print()
        print(f"The mean is: {results_mean:.2f} \u00B1 {results_std:.2f}")

    return float(results_mean), float(results_std)


# test of the code

input2 = [("constant",2),("constant", 3),("normal",10,3)]
n_samples2 = 4.4

rng = np.random.default_rng(2)

def func2(a,b,c):
    return a*b+c

mc_propagation(rng,input2,func2,n_samples2,write=True)

print("Hey, I reached this point!")
