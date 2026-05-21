"""
Preditores bimodais (Smith, 1981).

Mantêm uma tabela de contadores indexada pelos bits menos significativos
do PC. Cada contador codifica uma "confiança" na predição.

- 1 bit:  memoriza só o último resultado (00 = NT, 01 = T)
- 2 bits: contador saturado de 0 a 3
            0,1 = predizer Not-Taken
            2,3 = predizer Taken
          Precisa de DOIS erros consecutivos para mudar de decisão -
          isso evita que uma iteração atípica (ex: saída de loop)
          corrompa a predição.

A "histerese" do contador de 2 bits é a inovação central de Smith e o
motivo de ele ser dramaticamente melhor que o de 1 bit em laços.
"""

from .base import Predictor


def _hash_pc(pc: int, n_entries: int) -> int:
    """Indexa a tabela pelos bits menos significativos do PC.

    Desvios estão tipicamente alinhados em 4 bytes, então jogamos fora
    os 2 bits mais baixos (sempre zero) antes de pegar o resto.
    """
    return (pc >> 2) & (n_entries - 1)


class OneBitPredictor(Predictor):
    """Tabela de 1 bit por entrada. Memoriza o último resultado."""

    def __init__(self, n_entries: int = 1024):
        assert (n_entries & (n_entries - 1)) == 0, "n_entries deve ser potência de 2"
        self.n_entries = n_entries
        # Inicializa em False (not-taken). Poderia ser True; pouco importa
        # depois que o preditor "aquece".
        self.table = [False] * n_entries

    def predict(self, pc: int) -> bool:
        return self.table[_hash_pc(pc, self.n_entries)]

    def update(self, pc: int, taken: bool) -> None:
        self.table[_hash_pc(pc, self.n_entries)] = taken

    def storage_bits(self) -> int:
        return self.n_entries  # 1 bit por entrada

    @property
    def name(self) -> str:
        return f"1-bit ({self.n_entries} entradas)"


class TwoBitPredictor(Predictor):
    """Tabela de contadores saturados de 2 bits.

    Estado de cada contador:
        0 = Strongly NT
        1 = Weakly NT
        2 = Weakly T
        3 = Strongly T

    Predizer: contador >= 2  ->  taken
    Atualizar: se taken, incrementa (saturando em 3); senão, decrementa
                (saturando em 0).
    """

    # Constantes do contador saturado
    STRONG_NT = 0
    WEAK_NT = 1
    WEAK_T = 2
    STRONG_T = 3

    def __init__(self, n_entries: int = 1024, initial_state: int = WEAK_NT):
        assert (n_entries & (n_entries - 1)) == 0, "n_entries deve ser potência de 2"
        assert 0 <= initial_state <= 3
        self.n_entries = n_entries
        self.table = [initial_state] * n_entries

    def predict(self, pc: int) -> bool:
        return self.table[_hash_pc(pc, self.n_entries)] >= self.WEAK_T

    def update(self, pc: int, taken: bool) -> None:
        i = _hash_pc(pc, self.n_entries)
        if taken:
            if self.table[i] < self.STRONG_T:
                self.table[i] += 1
        else:
            if self.table[i] > self.STRONG_NT:
                self.table[i] -= 1

    def storage_bits(self) -> int:
        return self.n_entries * 2  # 2 bits por entrada

    @property
    def name(self) -> str:
        return f"2-bit ({self.n_entries} entradas)"
