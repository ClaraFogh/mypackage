import numpy as np
import matplotlib.pyplot as plt

def mc_propagation(rng, input, func, n_samples,write=False):

    samples_list = []

    for dist_type, *params in input:
        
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
        print(f"The mean with std is: {results_mean:.2f} \u00B1 {results_std:.2f}")

    return results_mean, results_std


# test of the code

input2 = [("constant",2),("constant", 3),("normal",10,3)]
n_samples2 = 4

rng = np.random.default_rng(2)

def func2(a,b,c):
    return a*b+c

mc_propagation(rng,input2,func2,n_samples2,write=True)

print("Hey, I reached this point!")
