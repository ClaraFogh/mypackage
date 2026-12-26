import numpy as np

from mypackage.kinds import RandomInput

class Normal(RandomInput):
    """Represents a normal distribution with a given mean and standard deviation.

    Attributes:
        mean: Mean of the distribution.
        std: Standard deviation of the distribution. Must be non-negative.
    """

    def __init__(self, mean: float, std: float) -> None:
        self.mean = mean
        self.std = std

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        """Draws samples from the normal distribution.

        Args:
            rng: Random number generator.
            n_samples: Number of samples to be drawn.

        Returns:
            One-dimensional Numpy array containing n_samples sampled values.
        """
        return rng.normal(self.mean, self.std, size = n_samples)


class Uniform(RandomInput):
    """Represents a uniform distribution between two limits.

    Attributes:
        low: Lower limit of the distribution.
        high: Upper limit of the distribution. Must be greater than or equal
            to the lower limit.
    """

    def __init__(self, low: float, high: float) -> None:
        self.low = low
        self.high = high

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        """Draws samples from the uniform distribution.

        Args:
            rng: Random number generator.
            n_samples: Number of samples to be drawn.

        Returns:
            One-dimensional Numpy array containing n_samples sampled values.
        """
        return rng.uniform(self.low, self.high, size = n_samples)


class Poisson(RandomInput):
    """Represents a Poisson distribution with a given lambda.

    Attributes:
        lam: Expected number of events within a given interval.
            Must be non-negative.
    """

    def __init__(self, lam: float) -> None:
        self.lam = lam

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        """Draws samples from the Poisson distribution.

        Args:
            rng: Random number generator.
            n_samples: Number of samples to be drawn.

        Returns:
            One-dimensional Numpy array containing n_samples sampled
            integer values.
        """
        return rng.poisson(self.lam, size = n_samples)


class Binomial(RandomInput):
    """Represents a binomial distribution for independent trials with a  
    constant probability of success.

    Attributes:
        n: Number of trials. Must be a non-negative integer.
        p: Probability of success per trial.  
            Must be greater than or equal to 0 and less than or equal to 1.
    """

    def __init__(self, n: int, p: float) -> None:
        self.n = n
        self.p = p

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        """Draws samples from the binomial distribution.

        Args:
            rng: Random number generator.
            n_samples: Number of samples to be drawn.

        Returns:
            One-dimensional Numpy array containing n_samples sampled  
            integers.
        """
        return rng.binomial(self.n, self.p, size = n_samples)