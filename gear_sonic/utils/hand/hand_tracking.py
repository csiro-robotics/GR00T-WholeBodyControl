from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

@dataclass
class FingerData:
    thumb: float
    thumb_spread: float
    index: float
    middle: float

class HandTracking(ABC):
    @abstractmethod
    def __call__(self, hand: np.ndarray) -> FingerData:
        """
        Convert a raw (26, 7) hand tracking reading into a more compact
        representation of finger curls.

        The mapping from the 26 joints to the 7 input angles is defined by
        the hand calibration data (see hand_calibration.py).
        """
        pass