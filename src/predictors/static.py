"""
Preditores estáticos.

Não aprendem nada — sempre retornam a mesma decisão (ou uma decisão fixa
baseada em uma propriedade da instrução). Existem como baseline: qualquer
preditor real precisa ser melhor que isto para justificar sua existência.
"""

from .base import Predictor


class AlwaysTaken(Predictor):
    """Sempre prevê tomado.

    Funciona surpreendentemente bem porque a maioria dos desvios em laços
    são tomados (loops repetem). Mas erra todas as saídas de loop e todos
    os 'if' que não disparam.
    """

    def predict(self, pc: int) -> bool:
        return True

    def update(self, pc: int, taken: bool) -> None:
        pass  # não aprende nada

    def storage_bits(self) -> int:
        return 0  # nenhum estado

    @property
    def name(self) -> str:
        return "Always-Taken"


class AlwaysNotTaken(Predictor):
    """Sempre prevê não-tomado. Baseline simétrico do AlwaysTaken."""

    def predict(self, pc: int) -> bool:
        return False

    def update(self, pc: int, taken: bool) -> None:
        pass

    def storage_bits(self) -> int:
        return 0

    @property
    def name(self) -> str:
        return "Always-NT"


class BTFNT(Predictor):
    """Backwards-Taken, Forwards-Not-Taken.

    Heurística estática esperta: desvios para trás (target < pc) tipicamente
    fecham laços e são tomados; desvios para frente são condicionais e geralmente
    não tomados. Usa apenas a direção do desvio, sem aprender.

    NOTA: precisa do endereço-alvo do desvio para funcionar. Nosso trace
    fornece isso. Quando o alvo não está disponível, cai para always-taken.
    """

    def __init__(self):
        # Guarda o último alvo visto por PC só para conseguir prever
        # mesmo quando o trace não passa o alvo (defesa do código).
        self._last_target: dict[int, int] = {}

    def predict(self, pc: int, target: int | None = None) -> bool:
        if target is None:
            target = self._last_target.get(pc)
        if target is None:
            return True  # sem info, chuta tomado
        return target < pc  # backwards = taken

    def update(self, pc: int, taken: bool, target: int | None = None) -> None:
        if target is not None:
            self._last_target[pc] = target

    def storage_bits(self) -> int:
        return 0  # decisão é função pura do PC e do alvo

    @property
    def name(self) -> str:
        return "BTFNT"
