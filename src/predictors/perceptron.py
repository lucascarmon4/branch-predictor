"""
Preditor Perceptron (Jiménez & Lin, 2001).

Substitui a Pattern History Table de contadores por uma tabela de
perceptrons — neurônios lineares clássicos. Cada perceptron tem
N+1 pesos inteiros (N para a história, 1 para o bias).

Vantagem fundamental sobre gshare: o custo de armazenamento cresce
LINEARMENTE com o comprimento da história (N pesos), enquanto em
gshare crescer a história em 1 bit dobra o tamanho da PHT.
Isso permite explorar históricos muito mais longos (40+ bits) que
seriam proibitivos em gshare.

Algoritmo:
  Predição:
    y = bias + sum( w_i * h_i )  para i = 1..N
    onde h_i ∈ {-1, +1} é o i-ésimo bit do histórico
    Predizer TAKEN se y >= 0.

  Treinamento (regra do perceptron):
    Se a predição estava errada OU |y| <= threshold:
      bias += t          (t = +1 se taken, -1 caso contrário)
      para cada i: w_i += t * h_i
    Saturar pesos em [-128, 127] (8 bits com sinal).

O treinamento "fraco quando confiante" (|y| > threshold pula treinamento)
acelera convergência e estabiliza pesos para padrões já aprendidos.
Threshold ótimo derivado empiricamente: theta = floor(1.93 * N + 14).

Variantes deste preditor estão em todos os processadores Intel desde
Sandy Bridge e AMD desde Bulldozer.
"""

from .base import Predictor


def _clamp(v: int, lo: int = -128, hi: int = 127) -> int:
    """Satura inteiro em [lo, hi] - simula pesos de 8 bits com sinal."""
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


class Perceptron(Predictor):
    """Preditor perceptron com pesos saturados de 8 bits.

    Parâmetros típicos:
      - n_perceptrons = 128 a 1024 (mais perceptrons = menos aliasing de PC)
      - history_length = 24 a 64
    """

    WEIGHT_BITS = 8  # pesos saturados em 8 bits com sinal

    def __init__(self, n_perceptrons: int = 256, history_length: int = 24):
        assert (n_perceptrons & (n_perceptrons - 1)) == 0
        self.n_perceptrons = n_perceptrons
        self.mask = n_perceptrons - 1
        self.history_length = history_length

        # Threshold de treinamento (Jiménez & Lin, fórmula empírica)
        self.threshold = int(1.93 * history_length + 14)

        # Cada perceptron tem (history_length + 1) pesos:
        # weights[i][0] é o bias, weights[i][1..N] são pesos da história.
        self.weights: list[list[int]] = [
            [0] * (history_length + 1) for _ in range(n_perceptrons)
        ]

        # Histórico global compartilhado, como -1/+1 em vez de False/True
        # para simplificar o produto interno.
        self.history: list[int] = [0] * history_length

        # Estado salvo entre predict() e update() para a regra de treinamento
        self._last_y: int = 0
        self._last_history: list[int] = list(self.history)
        self._last_idx: int = 0

    def _index(self, pc: int) -> int:
        return (pc >> 2) & self.mask

    def predict(self, pc: int) -> bool:
        idx = self._index(pc)
        w = self.weights[idx]

        # y = bias + dot(weights, history)
        y = w[0]
        for k in range(self.history_length):
            y += w[k + 1] * self.history[k]

        # Salva o estado para o update poder treinar
        self._last_y = y
        self._last_history = list(self.history)  # snapshot
        self._last_idx = idx

        return y >= 0

    def update(self, pc: int, taken: bool) -> None:
        t = 1 if taken else -1
        predicted_taken = self._last_y >= 0

        # Treinar se errou OU se a confiança era baixa (|y| <= threshold)
        wrong = (predicted_taken != taken)
        weak = abs(self._last_y) <= self.threshold

        if wrong or weak:
            w = self.weights[self._last_idx]
            # Atualiza o bias na direção do resultado real
            w[0] = _clamp(w[0] + t)
            # Atualiza cada peso: w_i += t * h_i
            # Isso aumenta o peso quando o bit i "concorda" com o resultado.
            for k in range(self.history_length):
                w[k + 1] = _clamp(w[k + 1] + t * self._last_history[k])

        # Atualiza o histórico global (shift à esquerda, novo bit no fim)
        self.history.append(t)
        self.history.pop(0)

    def storage_bits(self) -> int:
        # Pesos: n_perceptrons * (history+1) * 8 bits
        # Histórico: 1 bit por posição (a representação -1/+1 cabe em 1 bit)
        return (self.n_perceptrons * (self.history_length + 1) * self.WEIGHT_BITS
                + self.history_length)

    @property
    def name(self) -> str:
        return f"Perceptron (n={self.n_perceptrons}, hist={self.history_length})"
