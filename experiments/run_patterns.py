"""
Experimento 2: cada preditor avaliado em cada padrão ISOLADAMENTE.

O workload misto do run_baseline contamina o histórico do gshare com
branches de outros streams, mascarando sua força. Aqui rodamos cada
padrão sozinho para revelar o teto de desempenho de cada preditor.

Roda do diretório raiz:
    python -m experiments.run_patterns
"""

from src.predictors import (
    AlwaysTaken,
    TwoBitPredictor,
    GShare,
)
from src.trace import (
    loop_trace,
    alternating_trace,
    pattern_trace,
    random_trace,
)
from src.harness import run
import random


def fresh_predictors():
    """Constrói uma lista NOVA de preditores (estado limpo a cada padrão)."""
    return [
        AlwaysTaken(),
        TwoBitPredictor(n_entries=1024),
        GShare(history_bits=4, pht_entries=1024),
        GShare(history_bits=8, pht_entries=4096),
        GShare(history_bits=12, pht_entries=4096),
    ]


def evaluate_pattern(name: str, trace: list[tuple[int, bool]]) -> None:
    """Roda todos os preditores num único padrão e imprime miss% lado a lado."""
    print(f"\n{name} ({len(trace):,} branches)")
    print("-" * 50)
    for p in fresh_predictors():
        result = run(p, trace)
        print(f"  {p.name:<32} {result.misprediction_rate*100:>6.2f}%")


def main() -> None:
    rng = random.Random(42)
    N = 100_000  # mais branches por padrão para garantir aquecimento dos preditores

    # Padrão 1: laço com viés forte (95% taken)
    evaluate_pattern(
        "Laço viés 95% taken",
        list(loop_trace(pc=0x401020, n=N, taken_prob=0.95, rng=rng)),
    )

    # Padrão 2: alternating - o calcanhar de Aquiles do 1-bit
    evaluate_pattern(
        "Alternating (TNTN...)",
        list(alternating_trace(pc=0x401020, n=N)),
    )

    # Padrão 3: período 3
    evaluate_pattern(
        "Padrão periódico TTF (período 3)",
        list(pattern_trace(pc=0x401020, n=N, pattern=[True, True, False])),
    )

    # Padrão 4: período 5
    evaluate_pattern(
        "Padrão periódico TFTTF (período 5)",
        list(pattern_trace(pc=0x401020, n=N, pattern=[True, False, True, True, False])),
    )

    # Padrão 5: período 8 (acima da capacidade do gshare hist=4, dentro de hist=8)
    evaluate_pattern(
        "Padrão periódico longo (período 8)",
        list(pattern_trace(pc=0x401020, n=N,
                           pattern=[True, True, False, True, False, False, True, False])),
    )

    # Padrão 6: aleatório - limite inferior teórico
    evaluate_pattern(
        "Aleatório 50/50 (piso teórico)",
        list(random_trace(pc=0x401020, n=N, taken_prob=0.5, rng=rng)),
    )


if __name__ == "__main__":
    main()
