"""
Geração de traces sintéticos de desvios.

Um trace é uma lista de (pc, taken) representando a sequência de desvios
executados por um programa. Aqui geramos padrões parametrizáveis que imitam
comportamentos reais:

  - loop:        laço com viés forte (ex: 95% tomado)
  - alternating: alterna T/N (loops curtos, padrões pares/ímpares)
  - pattern:     padrão periódico arbitrário (TTNTTN, etc.)
  - random:      pseudoaleatório (baseline inferior)
  - mixed:       combina vários padrões em PCs diferentes — mais realista

Cada padrão ocupa um PC distinto, então o preditor precisa aprender
a tratá-los separadamente (que é o ponto: a tabela indexada por PC).
"""

import random
from typing import Iterator


# Tipo do trace: lista de tuplas (pc, taken)
Branch = tuple[int, bool]


def loop_trace(pc: int, n: int, taken_prob: float = 0.95,
               rng: random.Random | None = None) -> Iterator[Branch]:
    """Desvio enviesado: tomado com probabilidade taken_prob.

    Modela o desvio que fecha um laço. Com 95% de viés, qualquer preditor
    dinâmico deveria acertar >95% (mesmo o de 1 bit).
    """
    rng = rng or random.Random()
    for _ in range(n):
        yield (pc, rng.random() < taken_prob)


def alternating_trace(pc: int, n: int) -> Iterator[Branch]:
    """T, N, T, N, ...

    O preditor de 1 bit erra TUDO aqui (sempre prevê o oposto do que
    vem depois). O de 2 bits também não consegue, fica oscilando entre
    Weak NT e Weak T. Só preditores com histórico capturam isso.
    """
    for i in range(n):
        yield (pc, i % 2 == 0)


def pattern_trace(pc: int, n: int, pattern: list[bool]) -> Iterator[Branch]:
    """Padrão periódico arbitrário: pattern[0], pattern[1], ..., pattern[k-1],
    pattern[0], pattern[1], ...

    Modela laços aninhados, máquinas de estado pequenas, etc.
    Para o preditor capturar, o histórico precisa ser >= len(pattern).
    """
    k = len(pattern)
    for i in range(n):
        yield (pc, pattern[i % k])


def random_trace(pc: int, n: int, taken_prob: float = 0.5,
                 rng: random.Random | None = None) -> Iterator[Branch]:
    """Desvio puramente aleatório. Limite inferior de qualquer preditor.

    Com taken_prob=0.5, o melhor que qualquer preditor pode fazer é 50%.
    """
    rng = rng or random.Random()
    for _ in range(n):
        yield (pc, rng.random() < taken_prob)


def mixed_workload(n_per_branch: int = 50_000, seed: int = 42) -> list[Branch]:
    """Workload composto: simula um programa real com vários desvios distintos.

    Pega N desvios de cada padrão, em PCs diferentes, e intercala. Isso força
    o preditor a manter múltiplas predições simultaneamente (que é a função
    de indexar a tabela pelo PC).

    Retorna uma lista (não iterator) para ser fácil de consumir múltiplas vezes
    com preditores diferentes.
    """
    rng = random.Random(seed)

    # Cada padrão em um PC distinto. Espaçados por 0x24 bytes (9 instruções)
    # para evitar aliasing em tabelas indexadas por (pc>>2) & (n-1) com n
    # potência de 2 — colisão que destruiria o desempenho do bimodal.
    streams = [
        loop_trace(pc=0x401020, n=n_per_branch, taken_prob=0.95, rng=rng),
        loop_trace(pc=0x401044, n=n_per_branch, taken_prob=0.10, rng=rng),
        alternating_trace(pc=0x401068, n=n_per_branch),
        pattern_trace(pc=0x40108C, n=n_per_branch, pattern=[True, True, False]),
        pattern_trace(pc=0x4010B0, n=n_per_branch, pattern=[True, False, True, True, False]),
        random_trace(pc=0x4010D4, n=n_per_branch, taken_prob=0.5, rng=rng),
    ]

    # Materializa e embaralha (intercalação realista)
    materialized = [list(s) for s in streams]
    trace: list[Branch] = []
    indices = [0] * len(materialized)
    total = sum(len(s) for s in materialized)

    # Round-robin com pequena variação aleatória pra parecer menos artificial
    while len(trace) < total:
        for stream_id, stream in enumerate(materialized):
            if indices[stream_id] < len(stream):
                # Pega um chunk de 1 a 3 desvios desse stream
                chunk = rng.randint(1, 3)
                end = min(indices[stream_id] + chunk, len(stream))
                trace.extend(stream[indices[stream_id]:end])
                indices[stream_id] = end

    return trace
