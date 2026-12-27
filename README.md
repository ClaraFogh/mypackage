# A Python Package for Easier Data Analysis in the Lab

## Why this exists

This package is useful for easily handling errors in the lab, by using Monte Carlo simulations. 

It allows us to find the mean and standard deviation of the function results, without differentiating, while taking the input distributions into account. The function for calculating the results is passed to the Monte Carlo function, alongside the distributions or empirical data to use in the calculations.

## Installation

To use the package follow these steps:

1) Locate the `<> Code` button and copy the HTTPS link
2) Navigate to the folder where you want to clone the repository
3) In the terminal, write: `git clone <HTTPS link>`

You will also need to install the package into your desired environment. 

4) Activate the conda environment
5) Navigate to the directory containing the downloaded `pyproject.toml` file 
6) In the terminal, write: `pip install -e .`

The package can now be imported and used whenever the environment is active.

## Dependencies

The package was developed using the following versions:
- NumPy, version 2.5.4
- SciPy, version 1.18.1
- Matplotlib, version 3.11.2

## Main API

### Propagation functionality

The part of the package that handles propagation contains the following classes, which can be used for representing inputs to the `mc_propagation()` function:

#### Base class and general input classes:

| Class | Initialisation parameters | Description |
|:---|:---|:---|
|`RandomInput`| None | The base class for all other input classes. Defines the common `sample()` method that should be overridden by subclasses. |
|`Constant`| `value` | Represents a constant distribution. When `sample()` is called, the value passed during initialisation is returned.|
|`Empirical`| `data_array` | Represents a distribution based on empirical sample data. When `sample()` is called, a random element is drawn from the data with replacement.|
|`Model`| `model` | Class for drawing samples based on a function passed during initialisation. The function must accept a random number generator and return a single sample. When `sample()` is called, one sample is returned based on the model.|

#### Standard distributions:

| Class | Initialisation parameters | Description |
|:---|:---|:---|
|`Normal`| `mean`, `std` | When `sample()` is called, a sample from the normal distribution with the provided mean and std is returned. |
|`Poisson`| `lam` | When `sample()` is called, a sample from the Poisson distribution with the provided lambda value is returned. |
|`Uniform`| `low`, `high` | When `sample()` is called, a sample from the uniform distribution with the provided lower and upper limits is returned. |
|`Binomial`| `n`, `p` | When `sample()` is called, a sample from the binomial distribution with the provided number of trials and probability of success per trial is returned. |

#### `mc_propagation()` function:

This function takes instances of the input classes above, a random number generator as well as a mathematical function. Using these, it determines the mean and standard deviation of the result based on a preferably large number of simulations, specified by the user.

It works by sampling each element in `inputs` and using these in the mathematical function to calculate a result. The result is saved in a list before the process is repeated. The number of repetitions is determined by `n_samples`.

After performing the loop, the mean and standard deviation of the results are calculated.

The function returns the mean, std, and a list of all the results.

| Arg | Description |
|:---|:---|
|`rng`| Numpy random number generator. Can be seeded for reproducibility. |
|`inputs`| List of class instances to use for drawing samples. |
|`func`| The mathematical function used for calculating the results. |
|`n_samples`| Number of simulations to run. |
|`write`| If `True` the mean and std will be printed. Default is `False`. |
|`rounding`| Determines how to round the mean and std when printing. Default is `".2f"`. |


### Auto-fitting functionality

The package also has a function that automates curve fitting. It can handle data with and without an uncertainty on the x-data. In the case of uncertainty on x, two fits are performed.

It returns the fitted parameters, their uncertainties and the total uncertainty on the y-axis. It is also capable of plotting if needed.

## Example

### Using the mc_propagation() function

```python
from mypackage import Normal, Poisson, mc_propagation
import numpy as np

rng = np.random.default_rng(42)
input_list = [Normal(10,2), Poisson(4)]

mean, std, results = mc_propagation(
    rng = rng, 
    inputs = input_list, 
    func = lambda a,b : a*b, 
    n_samples = 5,              # more simulations should generally be used
    write = True)

print(results)
```

Output:

```text
The mean is: 56.23 ± 8.51
[63.656604957053176, 59.79838610994854, 42.95000627265999, 49.780330709392246, 64.95279133915186]
```

### Using the auto_fitting() function

Will be added at a later time...
