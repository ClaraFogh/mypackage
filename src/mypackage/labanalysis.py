from collections.abc import Callable

import numpy as np
import matplotlib.pyplot as plt
import scipy as sp

from .kinds import RandomInput

__all__ = ["mc_propagation", "auto_fitting"]

# MONTE CARLO - ERROR PROPAGATION

def mc_propagation(
        rng: np.random.Generator,
        inputs: list[RandomInput],
        func: Callable[..., float | np.ndarray],
        n_samples: int,
        write: bool = False,
        rounding: str = ".2f"
        ) -> tuple[float,float, list[float]]:

    """Performs Monte Carlo simulation in order to propagate uncertainties.  
    Accepts instances of classes that inherit from the RandomInput class.  

    Args:
        rng: Random number generator that should have a seed for reproducibility.
        inputs: List of class instances containing information on each type of  
                input from which to draw samples. Must contain a `sample` method.
        func: Function to calculate result based on samples.
        n_samples: Number of samples to take for each input.
        write: Determines whether to print resulting mean and uncertainty.
        rounding: Determines how to round the mean and std in the printed string.  
                Default is set to two decimal points.

    Returns:
        Tuple containing the resulting mean, standard deviation and a list  
            of all the results calculated by using the given function.

    Raises:
        ValueError: If n_samples is non-positive.

    Examples:
        >>> from mypackage import Normal, Poisson, mc_propagation
        >>> import numpy as np
        >>> rng = np.random.default_rng(42)
        >>> input = [Normal(10,2), Poisson(4)]
        >>> mean, std, result_array = mc_propagation(rng, input, lambda a,b : a*b, 1000)
        >>> print(mean, std)
        39.53683812043954 21.890370566455776
    """

    if n_samples <= 0:
       raise ValueError("Number of samples must be positive")

    func_results = []

    for _i in range(n_samples):
        
        samples_list = []
        
        for input in inputs:
            sample = input.sample(rng)
            samples_list.append(sample)

        result = func(*samples_list)
        func_results.append(result)

    results_mean = np.mean(func_results)
    results_std = np.std(func_results)

    if write:
        print()
        print(f"The mean is: {results_mean:{rounding}} \u00B1 {results_std:{rounding}}")

    return float(results_mean), float(results_std), func_results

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
