from collections.abc import Callable
from typing import Any
from numpy.typing import ArrayLike
import numpy as np

__all__ = ["RandomInput", "Constant", "Empirical", "Model"]

class RandomInput():
    """Base class for other input classes"""
    
    def sample(self, rng: np.random.Generator) -> Any:
        """This method should be overridden by any subclasses, and is meant  
        to draw a sample from the specific type of distribution etc.
        
        Args:
            rng: Random number generator.

        Returns:
            A single sample of the provided distribution, model, data etc.
        """
        ...


class Constant(RandomInput):
    """Represents a constant distribution with a given value.
    
    Attributes:
        value: The constant value.
    """

    def __init__(self, value: Any) -> None:
        self.value = value

    def sample(self, rng: np.random.Generator) -> Any:
        """Samples the distribution based on the given value.
        
        Args:
            rng: Random number generator. It's unused but is included for compatibility  
                with the sampling code of the Monte Carlo propagation function.

        Returns:
            The value itself.
        """
        return self.value


class Empirical(RandomInput):
    """Represents a distribution based on empirical sample data.
    
    Attributes:
        data_array: The empirical data from which to sample.  
            Must be a non-empty collection of measurements or observations.
    """

    def __init__(self, data_array: ArrayLike) -> None:
        self.data_array = data_array

    def sample(self, rng: np.random.Generator) -> Any:
        """Draws a sample from the given data with replacement.
        
        Args:
            rng: Random number generator.
                    
        Returns:
            A sample drawn from the data.
        """
        return rng.choice(self.data_array)

class Model(RandomInput):
    """Class for drawing samples based on a model.
    
    Attributes:
        model: A Callable that accepts a random number generator and returns a sample.
    """

    def __init__(self, model: Callable[[np.random.Generator], Any]) -> None:
        self.model = model

    def sample(self, rng: np.random.Generator) -> Any:
        """Draws a sample based on the given model.
        
        Args:
            rng: Random number generator.
                    
        Returns:
            A sample drawn based on the model.
        """
        return self.model(rng)