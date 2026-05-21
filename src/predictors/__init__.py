"""Pacote de preditores. Cada submódulo implementa uma classe de preditor."""

from .base import Predictor
from .static import AlwaysTaken, AlwaysNotTaken, BTFNT
from .bimodal import OneBitPredictor, TwoBitPredictor
from .gshare import GShare
from .tournament import Tournament
from .perceptron import Perceptron

__all__ = [
    "Predictor",
    "AlwaysTaken",
    "AlwaysNotTaken",
    "BTFNT",
    "OneBitPredictor",
    "TwoBitPredictor",
    "GShare",
    "Tournament",
    "Perceptron",
]
