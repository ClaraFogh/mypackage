from collections.abc import Callable
from typing import Any
import numpy as np

__all__ = ["RandomInput", "Constant", "Empirical", "Model"]

class RandomInput():

    def sample(self, rng: np.random.Generator, n_samples: int) -> Any:
        ...


class Constant(RandomInput):

    def __init__(self, value: float | int) -> None:
        self.value = value

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        return np.full(n_samples, self.value)


class Empirical(RandomInput):

    def __init__(self, data_array: np.ndarray) -> None:
        self.data_array = data_array

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        return rng.choice(self.data_array, n_samples)

class Model(RandomInput):

    def __init__(self, model: Callable[[np.random.Generator, int], Any]) -> None:
        self.model = model

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        return self.model(rng, n_samples)