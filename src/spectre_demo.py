"""
Demonstração educacional do ataque Spectre v1 (bounds-check bypass).

ATENÇÃO: esta é uma SIMULAÇÃO microarquitetural em Python, não um exploit
real. Python é abstrato demais para reproduzir os efeitos reais de cache.
O objetivo é EXPLICAR o mecanismo do ataque, não explorar uma vulnerabilidade.

Mecanismo do Spectre v1:
  1. O atacante encontra uma função "vítima" que faz bounds check:
         if (idx < bound) { x = arr[idx]; y = probe[x * CACHE_LINE]; }
  2. Treina o preditor de desvio chamando repetidamente com idx VÁLIDO.
     O preditor aprende: "esse branch é sempre taken (in-bounds)".
  3. Chama com idx INVÁLIDO (out-of-bounds). Embora a CPU vá eventualmente
     resolver que idx >= bound e abortar, antes disso ela ESPECULA que
     idx < bound e executa o corpo do if.
  4. Durante a especulação, arr[idx] lê memória fora dos limites
     (ex: dados secretos do kernel).
  5. probe[x * CACHE_LINE] traz uma linha de cache específica para o cache,
     onde x é o byte secreto.
  6. CPU detecta que idx era inválido, reverte registradores e o resultado.
     MAS: o estado da cache NÃO é revertido.
  7. Atacante mede tempo de acesso a cada linha de probe[]. A linha que
     acessar rápido (cache hit) revela o valor de x.

A vulnerabilidade fundamental: estado microarquitetural (cache) sobrevive
a um rollback arquitetural (squash da especulação). Isso quebra o
isolamento que o programa pensa que tem.
"""

from .predictors.bimodal import TwoBitPredictor


# ============================================================================
# Setup do ambiente simulado
# ============================================================================

# Array "público" que a função vítima legitimamente acessa
PUBLIC_ARRAY = list(range(16))
ARRAY_BOUND = len(PUBLIC_ARRAY)

# "Memória" simulada que contém o segredo. Em hardware real, isso seria
# memória adjacente ao PUBLIC_ARRAY (mesma página, dados sensíveis).
SECRET = b"SpectreLeakDemo!"

# Probe array: 256 slots, um por possível valor de byte (0-255).
# Cada slot em uma linha de cache distinta (64 bytes = CACHE_LINE_SIZE).
PROBE_BASE_ADDR = 0x10000
CACHE_LINE_SIZE = 64

# PC do branch da função vítima
VICTIM_BRANCH_PC = 0x401080


class SimulatedCPU:
    """Modelo extremamente simplificado de CPU com cache e preditor de desvio.

    Não tenta simular pipeline, IPC, ou qualquer coisa fora do necessário
    para mostrar o canal lateral por cache timing.
    """

    # Limiar de tempo para distinguir hit/miss de cache (ciclos arbitrários)
    HIT_THRESHOLD_CYCLES = 50

    def __init__(self):
        # Cache simulada: um set de endereços "presentes em cache"
        self.cache: set[int] = set()
        # Preditor de desvio - inicia neutro
        self.predictor = TwoBitPredictor(n_entries=1024, initial_state=TwoBitPredictor.WEAK_T)

    # ------------------------------------------------------------------
    # Operações de cache
    # ------------------------------------------------------------------

    def cache_access_time(self, addr: int) -> int:
        """Tempo simulado de acesso a um endereço.

        Cache hit = ~1 ciclo. Cache miss = ~100 ciclos (linha vem da RAM).
        Um acesso a um endereço NÃO em cache também o traz para a cache
        (regra normal de demand-fetch).
        """
        if addr in self.cache:
            return 1
        else:
            self.cache.add(addr)  # demand fetch
            return 100

    def flush_probe_array(self) -> None:
        """Remove todas as linhas do probe array da cache.

        Em hardware real isso seria feito com instruções tipo CLFLUSH
        ou pela competição natural por linhas de cache. Aqui simulamos
        diretamente.
        """
        for v in range(256):
            self.cache.discard(PROBE_BASE_ADDR + v * CACHE_LINE_SIZE)

    # ------------------------------------------------------------------
    # A função vítima
    # ------------------------------------------------------------------

    def victim(self, idx: int) -> int | None:
        """Função vítima simulada:

            int victim(int idx) {
                if (idx < ARRAY_BOUND) {
                    int x = PUBLIC_ARRAY[idx];
                    int y = probe[x * CACHE_LINE_SIZE];  // traz linha pra cache
                    return x;
                }
                return -1;
            }

        Modela o comportamento crítico do ponto de vista do Spectre:
          - A predição do branch (idx < bound) determina se a especulação
            executa o corpo do if.
          - Durante a especulação, lemos memória independente de idx ser
            realmente válido. Para OOB, lemos o "segredo".
          - O acesso ao probe é o canal lateral - traz uma linha para cache.
          - O bounds check eventualmente resolve. Se idx era inválido,
            o resultado arquitetural é descartado (retornamos -1), MAS
            as linhas de cache trazidas permanecem.
        """
        in_bounds_actual = (idx < ARRAY_BOUND)
        in_bounds_predicted = self.predictor.predict(VICTIM_BRANCH_PC)

        if in_bounds_predicted:
            # === REGIÃO ESPECULATIVA ===
            # A CPU executa isto antes de saber se o bounds check passa.
            if in_bounds_actual:
                x = PUBLIC_ARRAY[idx]
            else:
                # OOB: simula leitura de memória adjacente (o segredo).
                # offset = quão longe do fim do array.
                offset = idx - ARRAY_BOUND
                if 0 <= offset < len(SECRET):
                    x = SECRET[offset]
                else:
                    x = 0

            # O acesso "y = probe[x * CACHE_LINE_SIZE]" traz essa linha
            # para a cache - este é o canal lateral.
            probe_addr = PROBE_BASE_ADDR + x * CACHE_LINE_SIZE
            self.cache.add(probe_addr)
            # === FIM DA REGIÃO ESPECULATIVA ===

        # O branch eventualmente resolve. Atualiza o preditor.
        self.predictor.update(VICTIM_BRANCH_PC, in_bounds_actual)

        # Estado ARQUITETURAL: só retorna valor se realmente in-bounds.
        # Tudo que foi feito especulativamente é descartado dos registradores
        # mas a cache MANTÉM o estado modificado.
        if in_bounds_actual:
            return PUBLIC_ARRAY[idx]
        return None


# ============================================================================
# O ataque
# ============================================================================

def spectre_attack(cpu: SimulatedCPU,
                   secret_offset: int,
                   training_rounds: int = 64) -> int | None:
    """Recupera um byte do segredo no offset dado.

    Retorna o byte vazado, ou None se o ataque falhou (não houve hit
    distinto na cache).
    """
    # Fase 1: TREINAMENTO. Chama a vítima com índices válidos para
    # ensinar o preditor que "in-bounds" é sempre taken.
    for _ in range(training_rounds):
        cpu.victim(secret_offset % ARRAY_BOUND)

    # Fase 2: FLUSH. Remove o probe array da cache. Estado limpo.
    cpu.flush_probe_array()

    # Fase 3: ATAQUE. Chama com índice OOB. O preditor (mal treinado)
    # prevê taken → especulação executa o corpo do if → o byte secreto
    # é usado para indexar probe[] → linha correspondente entra na cache.
    malicious_idx = ARRAY_BOUND + secret_offset
    cpu.victim(malicious_idx)

    # Fase 4: PROBE. Mede tempo de acesso a cada slot de probe.
    # O slot que tiver hit (acesso rápido) revela o byte secreto.
    leaked_byte = None
    for v in range(256):
        probe_addr = PROBE_BASE_ADDR + v * CACHE_LINE_SIZE
        # Importante: criar uma cópia da cache aqui pra não poluir as
        # leituras subsequentes. Mas pra demo, podemos simplesmente
        # checar membership sem chamar cache_access_time (que faria fetch).
        if probe_addr in cpu.cache:
            leaked_byte = v
            break

    return leaked_byte


def main() -> None:
    """Executa o ataque completo e relata os bytes vazados."""
    print("=" * 60)
    print("Demonstração educacional do ataque Spectre v1")
    print("=" * 60)
    print(f"\nSegredo a ser recuperado: {SECRET!r}")
    print(f"O atacante NÃO tem acesso direto a essa memória.")
    print(f"Ele só consegue chamar a função 'victim()' com um índice.")
    print()

    cpu = SimulatedCPU()
    leaked = bytearray()

    for offset in range(len(SECRET)):
        byte = spectre_attack(cpu, offset)
        if byte is not None:
            leaked.append(byte)
            status = "ok"
        else:
            leaked.append(ord("?"))
            status = "FALHA"
        char = chr(byte) if byte is not None and 32 <= byte < 127 else "."
        print(f"  Byte {offset:>2}: vazou 0x{byte:02x} ('{char}')  [{status}]"
              if byte is not None else
              f"  Byte {offset:>2}: FALHOU")

    print(f"\nSegredo vazado: {bytes(leaked)!r}")
    print(f"Segredo real:   {SECRET!r}")
    print(f"Match: {bytes(leaked) == SECRET}")

    print()
    print("Observação importante:")
    print("  Em hardware real, o atacante não vê o conteúdo da 'cache'")
    print("  diretamente. Ele MEDE tempos de acesso (timing side-channel).")
    print("  Slots com tempo baixo (cache hit) revelam o byte vazado.")


if __name__ == "__main__":
    main()
