"""
Geração de plots para o paper.

Requer matplotlib. Se não estiver instalado:
    pip install matplotlib

Cada função salva um PNG em ./plots/. Os PNGs entram direto no artigo.
"""

import os
from .harness import Result


def _ensure_plots_dir() -> str:
    """Garante que ./plots/ existe e retorna o caminho."""
    os.makedirs("plots", exist_ok=True)
    return "plots"


def _import_mpl():
    """Importa matplotlib com mensagem de erro útil se falhar."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # backend sem GUI - só salva arquivo
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        raise SystemExit(
            "matplotlib não instalado. Rode:\n    pip install matplotlib"
        )


def plot_comparison_bars(results: list[Result], filename: str = "comparison.png",
                          title: str = "Taxa de misprediction por preditor") -> None:
    """Gráfico de barras: miss% para cada preditor.

    Ideal para a Tabela/Figura comparativa principal do paper.
    """
    plt = _import_mpl()
    out_dir = _ensure_plots_dir()

    names = [r.predictor_name for r in results]
    miss_rates = [r.misprediction_rate * 100 for r in results]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(names)), miss_rates, color="steelblue", edgecolor="black")

    # Anota o valor em cima de cada barra
    for bar, rate in zip(bars, miss_rates):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{rate:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Taxa de misprediction (%)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Salvo: {path}")


def plot_storage_vs_accuracy(results: list[Result],
                              filename: str = "storage_vs_accuracy.png") -> None:
    """Scatter: storage (bits, log scale) vs acurácia (%).

    Mostra a curva clássica de "retornos decrescentes" - cada vez precisa
    de mais bits para ganhar 1 ponto percentual a mais de acurácia.
    """
    plt = _import_mpl()
    out_dir = _ensure_plots_dir()

    # Filtra preditores estáticos (0 bits estraga o log scale)
    filtered = [r for r in results if r.storage_bits > 0]

    storages = [r.storage_bits for r in filtered]
    accs = [r.accuracy * 100 for r in filtered]
    names = [r.predictor_name for r in filtered]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(storages, accs, s=100, color="firebrick", zorder=3)

    # Anota cada ponto
    for x, y, name in zip(storages, accs, names):
        ax.annotate(name, (x, y), xytext=(8, 4), textcoords="offset points",
                    fontsize=8)

    ax.set_xscale("log")
    ax.set_xlabel("Armazenamento (bits, escala log)")
    ax.set_ylabel("Acurácia (%)")
    ax.set_title("Custo de armazenamento vs. acurácia")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()

    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Salvo: {path}")


def plot_learning_curves(curves: dict[str, list[tuple[int, float]]],
                          filename: str = "learning_curves.png") -> None:
    """Curvas de aprendizado: acurácia cumulativa ao longo do trace.

    curves[nome_preditor] = lista de (n_branches, acurácia)
    Visualiza quão rápido cada preditor converge - perceptron aquece
    mais devagar mas pode atingir patamar mais alto, etc.
    """
    plt = _import_mpl()
    out_dir = _ensure_plots_dir()

    fig, ax = plt.subplots(figsize=(10, 5))
    for name, curve in curves.items():
        xs = [p[0] for p in curve]
        ys = [p[1] * 100 for p in curve]
        ax.plot(xs, ys, label=name, linewidth=1.5)

    ax.set_xlabel("Número de desvios processados")
    ax.set_ylabel("Acurácia cumulativa (%)")
    ax.set_title("Curvas de aprendizado dos preditores")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Salvo: {path}")
