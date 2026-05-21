# Simulador de Preditores de Desvio

Projeto da disciplina de Arquitetura de Computadores — UniSantos, 2026.

Avaliação comparativa de preditores de desvio implementados em Python,
desde esquemas estáticos até preditores neurais baseados em perceptron,
com demonstração educacional do ataque Spectre v1.

## O que está implementado

**Preditores** (`src/predictors/`):
- `static.py` — Always-Taken, Always-NT, BTFNT (baseline)
- `bimodal.py` — 1-bit e 2-bit saturado de Smith (1981)
- `gshare.py` — GShare de McFarling (1993)
- `tournament.py` — Híbrido estilo Alpha 21264
- `perceptron.py` — Preditor neural de Jiménez-Lin (2001)

**Infraestrutura** (`src/`):
- `trace.py` — gerador de traces sintéticos (loops, alternating, periódicos, aleatório)
- `harness.py` — execução de benchmarks e cálculo de métricas
- `plots.py` — gráficos com matplotlib
- `spectre_demo.py` — simulação educacional do Spectre v1

**Experimentos** (`experiments/`):
- `run_baseline.py` — workload misto (cenário realista)
- `run_patterns.py` — cada padrão isolado (revela teto de cada preditor)
- `run_final.py` — experimento completo + gera plots para o paper

## Como rodar

Requer Python 3.10+. Sem dependências para os experimentos básicos.
Para os plots, é necessário matplotlib:

```bash
pip install matplotlib
```

```bash
# Experimento completo do paper (tabela + plots)
python -m experiments.run_final

# Cenários parciais
python -m experiments.run_baseline   # workload misto realista
python -m experiments.run_patterns   # padrões isolados

# Demo de Spectre v1
python -m src.spectre_demo
```

## Estrutura

```
branch-sim/
├── src/
│   ├── predictors/
│   │   ├── base.py        # Classe abstrata Predictor
│   │   ├── static.py
│   │   ├── bimodal.py
│   │   ├── gshare.py
│   │   ├── tournament.py
│   │   └── perceptron.py
│   ├── trace.py
│   ├── harness.py
│   ├── plots.py
│   └── spectre_demo.py
├── experiments/
│   ├── run_baseline.py
│   ├── run_patterns.py
│   └── run_final.py
└── plots/                  # gerado por run_final.py
    ├── comparison.png
    ├── storage_vs_accuracy.png
    └── learning_curves.png
```

## Notas sobre os resultados

A demo de Spectre vaza com sucesso os 16 bytes do segredo via canal lateral
de cache, replicando o mecanismo do CVE original.

No workload misto, o Perceptron é o melhor preditor (~26% miss), seguido
do GShare com histórico curto (~33%). GShare com histórico longo sofre
poluição do BHR pelos múltiplos streams entrelaçados — achado relevante
para discussão do paper.

No workload por padrão isolado, GShare e Perceptron atingem virtualmente
0% miss em todos os padrões estruturados (loops, alternating, periódicos),
revelando o teto teórico desses preditores.
