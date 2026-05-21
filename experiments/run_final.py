"""
Experimento final: gera todos os números e plots para o paper.

Roda do diretório raiz:
    python -m experiments.run_final

Pré-requisito para os plots: pip install matplotlib

O que produz:
  - Tabela comparativa completa no terminal
  - plots/comparison.png       - barras de miss% por preditor
  - plots/storage_vs_accuracy.png - curva de retornos decrescentes
  - plots/learning_curves.png  - quão rápido cada preditor converge
"""

from src.predictors import (
    AlwaysTaken,
    AlwaysNotTaken,
    OneBitPredictor,
    TwoBitPredictor,
    GShare,
    Tournament,
    Perceptron,
)
from src.trace import mixed_workload
from src.harness import run, run_with_curve, print_results_table


def build_predictors():
    """Lista de preditores avaliados. Cada um é uma instância nova."""
    return [
        AlwaysTaken(),
        AlwaysNotTaken(),
        OneBitPredictor(n_entries=1024),
        TwoBitPredictor(n_entries=1024),
        TwoBitPredictor(n_entries=4096),
        GShare(history_bits=4, pht_entries=1024),
        GShare(history_bits=8, pht_entries=4096),
        Tournament(local_entries=1024, global_history_bits=8,
                   global_pht_entries=4096, meta_entries=4096),
        Perceptron(n_perceptrons=256, history_length=24),
    ]


def main() -> None:
    print("=" * 65)
    print("Experimento final - comparação de preditores de desvio")
    print("=" * 65)

    print("\nGerando workload misto...")
    trace = mixed_workload(n_per_branch=50_000, seed=42)
    print(f"  Total de desvios: {len(trace):,}\n")

    # ------------------------------------------------------------------
    # Etapa 1: rodar todos os preditores, coletar resultado e curva
    # ------------------------------------------------------------------
    print("Rodando preditores (com curvas de aprendizado)...")
    results = []
    curves = {}
    for p in build_predictors():
        print(f"  {p.name}...")
        result, curve = run_with_curve(p, trace, n_samples=100)
        results.append(result)
        curves[p.name] = curve

    # Tabela no terminal
    print_results_table(results)

    # ------------------------------------------------------------------
    # Etapa 2: tentar gerar plots (silenciosamente pula se matplotlib falhar)
    # ------------------------------------------------------------------
    print("Gerando plots...")
    try:
        from src.plots import (
            plot_comparison_bars,
            plot_storage_vs_accuracy,
            plot_learning_curves,
        )
        plot_comparison_bars(results)
        plot_storage_vs_accuracy(results)
        # Para a curva de aprendizado, filtra preditores estáticos (linha plana)
        # e o 1-bit (visualmente ruim) para o plot ficar legível
        interesting = {k: v for k, v in curves.items()
                       if not k.startswith("Always") and not k.startswith("1-bit")}
        plot_learning_curves(interesting)
    except SystemExit as e:
        print(f"  Plots pulados: {e}")


if __name__ == "__main__":
    main()
