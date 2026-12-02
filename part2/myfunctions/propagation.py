import numpy as np
import matplotlib.pyplot as plt
from collections.abc import Callable
import numpy.typing
import typing

# MONTE CARLO - ERROR PROPAGATION

Distribution = (tuple[typing.Literal["constant"],float] 
                | tuple[typing.Literal["normal"],float,float] 
                | tuple[typing.Literal["poisson"],float]
                | tuple[typing.Literal["emperical"],numpy.typing.ArrayLike])

def mc_propagation(rng: np.random.Generator, data_input: list[Distribution], func: Callable[...,float], n_samples: int, write: bool = False) -> tuple[float,float]:

    samples_list = []

    for dist_type, *params in data_input:
        
        if dist_type == "constant":
            samples = np.full(n_samples,*params)         # type: ignore
            samples_list.append(samples)

        elif dist_type == "normal":
            samples = rng.normal(*params,n_samples)      # type: ignore
            samples_list.append(samples)
            
        elif dist_type == "poisson":
            samples = rng.poisson(*params,n_samples)     # type: ignore
            samples_list.append(samples)

        elif dist_type == "empirical":
            samples = rng.choice(*params,n_samples)      # type: ignore
            samples_list.append(samples)
        else:
            raise ValueError(f"Unknown distribution type: {dist_type}")

    samples_array = np.array(samples_list)
    
    func_results = []

    for values in zip(*samples_array):
        result = func(*values)
        func_results.append(result)

    results_mean = np.mean(func_results)
    results_std = np.std(func_results)

    if write:
        print()
        print(f"The mean is: {results_mean:.2f} \u00B1 {results_std:.2f}")

    return float(results_mean), float(results_std)

