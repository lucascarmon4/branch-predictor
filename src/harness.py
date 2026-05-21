"""
Harness de benchmark e cálculo de métricas.

Dado um preditor e um trace, executa a simulação:
  para cada (pc, taken_real) no trace:
      prev = preditor.predict(pc)
      se prev != taken_real: contabiliza misprediction
      preditor.update(pc, taken_real)

E reporta:
  - Taxa de misprediction (%)
  - MPKI (mispredictions per kilo-instructions) — assume frequência de desvio
  - IPC estimado dado uma penalidade de pipeline

O modelo de IPC é o clássico:
  IPC_efetivo = 1 / (1 + freq_desvio * taxa_miss * penalidade_ciclos)

Vem direto da fórmula de overhead em pipeline (Hennessy & Patterson cap.3).
"""

from dataclasses import dataclass
from .predictors.base import Predictor
from .trace import Branch


# Defaults plausíveis para um processador moderno
DEFAULT_BRANCH_FREQ = 0.20      # 20% das instruções são desvios condicionais
DEFAULT_MISPRED_PENALTY = 15    # ciclos perdidos por flush de pipeline


@dataclass
class Result:
    """Resultado de uma execução de preditor sobre um trace."""
    predictor_name: str
    n_branches: int
    n_mispredictions: int
    storage_bits: int

    @property
    def misprediction_rate(self) -> float:
        return self.n_mispredictions / self.n_branches if self.n_branches else 0.0

    @property
    def accuracy(self) -> float:
        return 1.0 - self.misprediction_rate

    def mpki(self, branch_freq: float = DEFAULT_BRANCH_FREQ) -> float:
        """Mispredictions per kilo-instructions.

        Se 20% das instruções são desvios e o preditor erra X% deles,
        então em 1000 instruções há 200 desvios * X = 200X mispredictions.
        """
        return 1000 * branch_freq * self.misprediction_rate

    def estimated_ipc(self,
                     branch_freq: float = DEFAULT_BRANCH_FREQ,
                     penalty: int = DEFAULT_MISPRED_PENALTY) -> float:
        """IPC efetivo estimado dado o overhead de mispredictions.

        Limite superior é 1.0 (um IPC ideal sem mispredictions).
        Não modela superscalar, paralelismo de instruções, etc -
        é uma estimativa de OVERHEAD relativo, não IPC absoluto.
        """
        overhead = branch_freq * self.misprediction_rate * penalty
        return 1.0 / (1.0 + overhead)


def run(predictor: Predictor, trace: list[Branch]) -> Result:
    """Roda o preditor sobre o trace e retorna o resultado."""
    misses = 0
    for pc, taken in trace:
        if predictor.predict(pc) != taken:
            misses += 1
        predictor.update(pc, taken)

    return Result(
        predictor_name=predictor.name,
        n_branches=len(trace),
        n_mispredictions=misses,
        storage_bits=predictor.storage_bits(),
    )


def run_with_curve(predictor: Predictor, trace: list[Branch],
                   n_samples: int = 100) -> tuple[Result, list[tuple[int, float]]]:
    """Roda o preditor e amostra a acurácia cumulativa ao longo do tempo.

    Retorna (resultado_final, curva) onde curva é uma lista de
    (n_branches_processados, acurácia_cumulativa).

    Usado para gerar curvas de aprendizado nos plots — visualiza
    quão rápido cada preditor converge para seu desempenho assintótico.
    """
    misses = 0
    curve: list[tuple[int, float]] = []
    step = max(1, len(trace) // n_samples)

    for i, (pc, taken) in enumerate(trace):
        if predictor.predict(pc) != taken:
            misses += 1
        predictor.update(pc, taken)

        if (i + 1) % step == 0 or i == len(trace) - 1:
            acc = 1.0 - misses / (i + 1)
            curve.append((i + 1, acc))

    result = Result(
        predictor_name=predictor.name,
        n_branches=len(trace),
        n_mispredictions=misses,
        storage_bits=predictor.storage_bits(),
    )
    return result, curve


def print_results_table(results: list[Result]) -> None:
    """Imprime uma tabela comparativa formatada para o terminal."""
    # Cabeçalho
    print()
    print(f"{'Preditor':<28} {'Storage':>10} {'Miss %':>8} {'MPKI':>7} {'IPC est.':>9}")
    print("-" * 65)

    # Linhas
    for r in results:
        print(
            f"{r.predictor_name:<28} "
            f"{r.storage_bits:>10} "
            f"{r.misprediction_rate*100:>7.2f}% "
            f"{r.mpki():>7.2f} "
            f"{r.estimated_ipc():>9.3f}"
        )
    print()
