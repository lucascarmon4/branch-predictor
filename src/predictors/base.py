"""
Interface base para preditores de desvio.

Todo preditor concreto herda de Predictor e implementa predict() e update().
O contrato é simples: dado o PC (endereço da instrução de desvio), o preditor
retorna True (taken) ou False (not-taken). Depois, o harness chama update()
com o resultado real para o preditor aprender.
"""

from abc import ABC, abstractmethod


class Predictor(ABC):
    """Classe base abstrata para preditores de desvio."""

    @abstractmethod
    def predict(self, pc: int) -> bool:
        """Retorna a previsão (True = taken, False = not-taken) para o PC dado."""
        ...

    @abstractmethod
    def update(self, pc: int, taken: bool) -> None:
        """Atualiza o estado interno do preditor com o resultado real do desvio."""
        ...

    @abstractmethod
    def storage_bits(self) -> int:
        """Retorna o consumo total de armazenamento do preditor em bits.

        Usado para comparar preditores em base justa (acurácia por bit gasto).
        """
        ...

    @property
    def name(self) -> str:
        """Nome curto para tabelas e gráficos. Pode ser sobrescrito."""
        return self.__class__.__name__
