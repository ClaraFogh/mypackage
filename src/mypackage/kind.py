from collections.abc import Callable
from typing import Any
import numpy as np

class RandomInput():

    def sample(self, rng: np.random.Generator, n_samples: int) -> Any:
        ...


class Constant(RandomInput):

    def __init__(self, ) -> None:
        