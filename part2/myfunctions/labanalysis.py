from collections.abc import Callable
import numpy.typing
import typing

import numpy as np
import matplotlib.pyplot as plt
import scipy as sp

# MONTE CARLO - ERROR PROPAGATION

Distribution = (tuple[typing.Literal["constant"],float]
                | tuple[typing.Literal["uniform"],float,float] 
                | tuple[typing.Literal["normal"],float,float] 
                | tuple[typing.Literal["poisson"],float]
                | tuple[typing.Literal["empirical"],numpy.typing.ArrayLike])

def mc_propagation(
        rng: np.random.Generator, 
        data_input: list[Distribution], 
        func: Callable[..., float | np.ndarray], 
        n_samples: int, 
        write: bool = False,
        rounding: str | None = ".2f"
        ) -> tuple[float,float]:
    
    """Performs Monte Carlo simulation in order to propagate uncertainties.  
    Accepts: constant, normal, poisson and empirical distribution types.
    
    Args:
        rng: Random number generator that should have a seed for reproducibility.
        data_input: List of tuples containing information on each type of  
                distribution from which to draw samples.
        func: Function to calculate result based on samples.
        n_sample: Number of samples to take for each distribution.
        write: Determines whether to print resulting mean and uncertainty.
        rounding: Determines how to round the mean and std in the printed string.  
                Default is set to None.
    
    Returns:
        Tuple containing the resulting mean and standard deviation.
    
    Raises:
        ValueError: If unknown distribution type is passed.

    Examples:
    >>> rng = np.random.default_rng(42)
    >>> input = [("normal", 10, 2), ("poisson", 4)]
    >>> def func(a,b):
    ...    return a*b
    >>> mc_propagation(rng, input, func, 1000)
    (39.1824271384842, 21.473278989802957)
    """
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

        elif dist_type == "uniform":
            samples = rng.uniform(*params,n_samples)     # type: ignore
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
        print(f"The mean is: {results_mean:{rounding}} \u00B1 {results_std:{rounding}}")

    return float(results_mean), float(results_std)


# CURVE_FITTING FUNCTION (just for fun)

def auto_fitting(x_data: np.ndarray, y_data: np.ndarray, sigma_x: np.ndarray | None, sigma_y: np.ndarray, func: Callable[..., float | np.ndarray], p0: tuple[float,...] | None = None, maxfev: int = 0, plot: bool = True) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    """Automatically performs a curve_fit. Works both with and without an x-error.

    If x-errors are provided, an initial fit is performed using only the y-errors. \\
    The x-errors are then propagated into y-errors using numerical differentiation and the law of error propagation. \\
    A second fit is performed using the combined uncertainty.

    Args:
        x_data: Measured values. 
        y_data: Measured values.
        sigma_x: Uncertainties on the x-values.
            Pass "None" to exclude x-errors from the fit.
        sigma_y: Uncertainties on the y-values.
        func: Mathematical model of the form func(x, *params).
        p0: Initial guesses for the fitting parameters.
        maxfev: Maximum number of function evaluations per fit.
            If 0, the fitting algorithm determines the limit.
        plot: Whether to draw the plot or not.

    Returns:
        A tuple containing:
            par: Found fitting parameters.
            sigma_par: Uncertainties of the fitted parameters.
            sigma_y_total: Total y-uncertainties used in
                the final fit, to be used in chi2 e.g.

    Raises:
        RuntimeError: If numerical differentiation fails.
    """

    par, cov = sp.optimize.curve_fit(func, x_data, y_data, sigma = sigma_y, absolute_sigma = True, p0 = p0, maxfev = maxfev)

    sigma_y_total = sigma_y     # Initialised in case of no x-error

    if sigma_x is not None:

        derivative = sp.differentiate.derivative(func, x_data, args=tuple(par))

        if not np.all(derivative.success):
            raise RuntimeError("Numerical differentiation failed somewhere")

        df_dx = derivative.df

        sigma_y_from_x = abs(df_dx)*sigma_x

        sigma_y_total = np.sqrt(sigma_y**2+sigma_y_from_x**2)

        par, cov = sp.optimize.curve_fit(func, x_data, y_data, sigma = sigma_y_total, absolute_sigma = True, p0 = tuple(par), maxfev = maxfev)
        
    sigma_par = np.sqrt(np.diagonal(cov))

    if plot:

        x_model = np.linspace(x_data.min(),x_data.max(),1000)
        y_model = func(x_model,*par)

        plt.plot(x_model, y_model, label="Fit")

        plt.errorbar(x_data, y_data, xerr=sigma_x, yerr=sigma_y, fmt=".", label="Data", capsize=2.5)

        plt.xlabel("x")
        plt.ylabel("f(x)")
        plt.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize = 9)
        plt.grid(True,color="grey",alpha = 0.3)

    return par, sigma_par, sigma_y_total
