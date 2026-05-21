"""
Experimento 1: comparação dos preditores baseline em workload misto.

Roda do diretório raiz do projeto:
    python -m experiments.run_baseline
"""

from src.predictors import (
    AlwaysTaken,
    AlwaysNotTaken,
    OneBitPredictor,
    TwoBitPredictor,
    GShare,
)
from src.trace import mixed_workload
from src.harness import run, print_results_table


def main() -> None:
    # Gera o workload uma vez e reusa para todos os preditores (comparação justa)
    print("Gerando workload misto (6 padrões x 50k desvios)...")
    trace = mixed_workload(n_per_branch=50_000, seed=42)
    print(f"Total de desvios: {len(trace):,}")

    # Cada preditor é instanciado fresh - estado inicial limpo
    predictors = [
        AlwaysTaken(),
        AlwaysNotTaken(),
        OneBitPredictor(n_entries=1024),
        TwoBitPredictor(n_entries=1024),
        TwoBitPredictor(n_entries=4096),
        # Três configurações de gshare para ver o efeito do tamanho do histórico
        GShare(history_bits=4, pht_entries=1024),
        GShare(history_bits=8, pht_entries=4096),
        GShare(history_bits=12, pht_entries=4096),
    ]

    results = []
    for p in predictors:
        print(f"  Rodando {p.name}...")
        results.append(run(p, trace))

    print_results_table(results)


if __name__ == "__main__":
    main()
