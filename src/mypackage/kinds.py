from collections.abc import Callable
from typing import Any
import numpy as np

__all__ = ["RandomInput", "Constant", "Empirical", "Model"]

class RandomInput():
    """Base class for other input classes"""
    
    def sample(self, rng: np.random.Generator, n_samples: int) -> Any:
        """This method should be overridden by any subclasses, and is meant  
        to draw a number of samples from the specific type of distribution etc.
        
        Args:
            rng: Random number generator.
            n_samples: Number of samples to be drawn.
        
        Returns:
            
        """
        ...


class Constant(RandomInput):
    """Represents a constant distribution with a given value.
    
    Attributes:
        value: The constant value.
    """

    def __init__(self, value: float | int) -> None:
        self.value = value

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        """Samples the distribution based on the given value and number of samples provided.
        
        Args:
            rng: Random number generator. It's unused but is included for compatibility  
                with the sampling code of the Monte Carlo propagation function.
            n_samples: Number of samples to be drawn from the distribution.

        Returns:
            Numpy array filled with the given value of length n_samples.
        """
        
        return np.full(n_samples, self.value)


class Empirical(RandomInput):
    """Represents a distribution based on empirical sample data.
    
    Attributes:
        data_array: The empirical data from which to sample.
    """

    def __init__(self, data_array: np.ndarray) -> None:
        self.data_array = data_array

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        """Draws samples from the given data array with replacement.
        
        Args:
            rng: Random number generator.
            n_samples: Number of samples to be drawn.
        
        Returns:
            Numpy array filled with the samples drawn from the data array of length n_samples.
        """
        return rng.choice(self.data_array, n_samples)

class Model(RandomInput):
    """Blueprint for drawing samples based on a model.
    
    Attributes:
        model: The model in question, could be exponential, lognormal etc.
    """

    def __init__(self, model: Callable[[np.random.Generator, int], Any]) -> None:
        self.model = model

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        """Draws samples based on the given model.
        
        Args:
            rng: Random number generator.
            n_samples: Number of samples to be drawn.
        
        Returns:
            Numpy array filled with the samples drawn based on the model.
        """
        return self.model(rng, n_samples)