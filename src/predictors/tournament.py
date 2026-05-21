"""
Preditor de Torneio (Hybrid / Tournament).

Inspirado no preditor do DEC Alpha 21264 (Kessler, 1999). A ideia central:
preditores diferentes acertam padrões diferentes. Em vez de escolher um,
mantemos DOIS preditores em paralelo (um bimodal local, um gshare global)
e um terceiro preditor — o "meta-preditor" — aprende qual dos dois é mais
confiável para cada região do código.

Estrutura:
  - Preditor LOCAL: bimodal de 2 bits indexado pelo PC.
    Bom em loops com viés forte.
  - Preditor GLOBAL: gshare (PC XOR BHR).
    Bom em padrões correlacionados e periódicos.
  - META-PREDITOR: contador de 2 bits indexado pelo BHR global.
    Estado 0,1 = preferir local; 2,3 = preferir global.

Regra de atualização do meta-preditor:
  - Se AMBOS acertam ou AMBOS erram: não muda (nenhum é "melhor" nessa amostra).
  - Se só LOCAL acerta: meta decrementa (favorece local).
  - Se só GLOBAL acerta: meta incrementa (favorece global).

Esse esquema só pode melhorar os dois preditores isolados (ou no pior caso
empatar), porque o meta sempre escolhe o que historicamente acertou mais.
"""

from .base import Predictor
from .bimodal import TwoBitPredictor, _hash_pc
from .gshare import GShare


class Tournament(Predictor):
    """Torneio estilo Alpha 21264: local (bimodal) + global (gshare) + meta."""

    def __init__(self,
                 local_entries: int = 1024,
                 global_history_bits: int = 12,
                 global_pht_entries: int = 4096,
                 meta_entries: int = 4096):
        assert (meta_entries & (meta_entries - 1)) == 0

        self.local = TwoBitPredictor(n_entries=local_entries)
        self.global_pred = GShare(history_bits=global_history_bits,
                                   pht_entries=global_pht_entries)

        # Meta-preditor: contador de 2 bits indexado pelo BHR global.
        # Estado >= 2 → escolher GLOBAL; senão LOCAL.
        self.meta_entries = meta_entries
        self.meta_mask = meta_entries - 1
        self.meta = [TwoBitPredictor.WEAK_NT] * meta_entries

        # Cache da última predição para que update() saiba o que cada
        # preditor falou (sem ter que reconsultar - estado limpo).
        self._last_local: bool = False
        self._last_global: bool = False
        self._last_choice_global: bool = False

    def _meta_index(self) -> int:
        # Indexamos o meta pelo BHR global - a intuição é que "qual preditor
        # é melhor" depende do contexto recente de execução.
        return self.global_pred.bhr & self.meta_mask

    def predict(self, pc: int) -> bool:
        self._last_local = self.local.predict(pc)
        self._last_global = self.global_pred.predict(pc)

        # Meta decide qual usar
        meta_val = self.meta[self._meta_index()]
        self._last_choice_global = meta_val >= TwoBitPredictor.WEAK_T

        return self._last_global if self._last_choice_global else self._last_local

    def update(self, pc: int, taken: bool) -> None:
        # ATENÇÃO À ORDEM: atualizamos o meta ANTES de atualizar o global,
        # porque o índice do meta depende do BHR ATUAL (de antes de
        # incorporar o novo bit). Se atualizássemos o global primeiro,
        # o BHR já teria mudado.
        local_correct = (self._last_local == taken)
        global_correct = (self._last_global == taken)

        if local_correct != global_correct:
            # Exatamente um acertou - ajusta o meta
            idx = self._meta_index()
            if global_correct and self.meta[idx] < TwoBitPredictor.STRONG_T:
                self.meta[idx] += 1  # favorecer global
            elif local_correct and self.meta[idx] > TwoBitPredictor.STRONG_NT:
                self.meta[idx] -= 1  # favorecer local

        # Atualiza ambos os preditores subordinados independentemente
        self.local.update(pc, taken)
        self.global_pred.update(pc, taken)

    def storage_bits(self) -> int:
        return (self.local.storage_bits()
                + self.global_pred.storage_bits()
                + self.meta_entries * 2)

    @property
    def name(self) -> str:
        return f"Tournament (local+gshare+meta={self.meta_entries})"
