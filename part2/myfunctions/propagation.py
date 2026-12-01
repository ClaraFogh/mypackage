import numpy as np
import matplotlib.pyplot as plt

input = [("type1",1,1),("type2",2),("type3", 3,3,3)]
n_samples = 4

def mc_propagation(rng, input, func, n_samples):

    sample_list = []

    for dist_type, *params in input:
        
        if dist_type[0] == "constant":
            samples = np.full(n_samples,*params)

        elif dist_type[0] == "normal":
            samples = rng.normal(*params,n_samples)
            
        elif dist_type[0] == "poisson":
            samples = rng.poisson(*params,n_samples)

        elif dist_type[0] == "empirical":
            samples = rng.choice(*params,n_samples)