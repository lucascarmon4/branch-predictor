"""
Preditor GShare (McFarling, 1993).

Combina duas fontes de informação na indexação da tabela:
  1. O PC do branch (qual branch é)
  2. O Branch History Register global (o que aconteceu nos últimos N branches)

A função de indexação é o XOR dos dois. Isso é o que diferencia gshare do
preditor de dois níveis original (Yeh-Patt): em vez de concatenar PC e histórico
(consumindo o dobro de bits), o XOR mistura os dois usando o mesmo espaço.

Por que funciona:
  - Padrões periódicos (TTFTTF) ficam codificados no histórico, então a mesma
    instrução com históricos diferentes acessa entradas diferentes da PHT.
  - Branches correlacionados (ex: 'if x' seguido de 'if x') compartilham bits
    do histórico, então um aprende o comportamento do outro indiretamente.
  - O XOR distribui melhor o uso da PHT que a concatenação simples,
    reduzindo aliasing destrutivo entre PCs próximos.

Usado em produção no AMD K8 (Athlon 64), Sun UltraSPARC III e como baseline
em quase toda pesquisa moderna de preditores.
"""

from .base import Predictor
from .bimodal import TwoBitPredictor, _hash_pc


class GShare(Predictor):
    """GShare com PHT de contadores saturados de 2 bits.

    Parâmetros típicos da literatura:
      - history_bits = 10 a 14 (mais histórico captura padrões mais longos,
        mas demora mais para aquecer)
      - pht_entries = 2^history_bits a 2^(history_bits+2)
    """

    def __init__(self, history_bits: int = 12, pht_entries: int = 4096):
        assert (pht_entries & (pht_entries - 1)) == 0, "pht_entries deve ser potência de 2"
        assert history_bits >= 1
        self.history_bits = history_bits
        self.history_mask = (1 << history_bits) - 1
        self.pht_entries = pht_entries
        self.pht_mask = pht_entries - 1

        # Branch History Register global. Inicializa em 0 - aquecimento natural
        # nos primeiros branches do trace.
        self.bhr = 0

        # Pattern History Table de contadores saturados de 2 bits.
        # Inicializa em WEAK_NT para casar com o TwoBitPredictor.
        self.pht = [TwoBitPredictor.WEAK_NT] * pht_entries

    def _index(self, pc: int) -> int:
        """Calcula índice na PHT: (PC >> 2) XOR BHR, mascarado pro tamanho da tabela.

        Os bits do PC que sobram (acima do tamanho da tabela) ainda contribuem
        via XOR — qualquer bit de PC que coincida com um bit de BHR causa
        cancelamento. Isso é intencional e bom: aumenta a entropia do índice.
        """
        return ((pc >> 2) ^ self.bhr) & self.pht_mask

    def predict(self, pc: int) -> bool:
        return self.pht[self._index(pc)] >= TwoBitPredictor.WEAK_T

    def update(self, pc: int, taken: bool) -> None:
        # Atualiza o contador na entrada indexada por (PC XOR BHR_atual).
        # IMPORTANTE: usa o BHR de ANTES da atualização. O shift do histórico
        # só acontece DEPOIS de atualizar a PHT, pra manter consistência com
        # o predict() que aconteceu logo antes.
        i = self._index(pc)
        if taken:
            if self.pht[i] < TwoBitPredictor.STRONG_T:
                self.pht[i] += 1
        else:
            if self.pht[i] > TwoBitPredictor.STRONG_NT:
                self.pht[i] -= 1

        # Atualiza o BHR: shift à esquerda, introduz o novo bit, mascara
        # pro número de bits configurado.
        self.bhr = ((self.bhr << 1) | (1 if taken else 0)) & self.history_mask

    def storage_bits(self) -> int:
        # BHR (um registrador) + PHT (2 bits por entrada)
        return self.history_bits + self.pht_entries * 2

    @property
    def name(self) -> str:
        return f"GShare (hist={self.history_bits}, pht={self.pht_entries})"
