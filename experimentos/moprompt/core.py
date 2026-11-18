"""
Núcleo do framework MOPrompt — SEM dependências externas (só biblioteca padrão).

Contém:
  - Individual: um prompt candidato com seus dois objetivos (custo, erro).
  - dominates / fast_non_dominated_sort / crowding_distance: NSGA-II.
  - nsga2_select / binary_tournament: seleção.
  - hypervolume_2d: indicador de qualidade multi-objetivo (minimização).
  - extract_final_answer / exact_match: avaliação de respostas numéricas (GSM8K).

Esta parte é testável offline (ver smoke_test.py). Os modelos pagos/GPU
(operador gerador e avaliadores) ficam em operators.py e evaluators.py.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field


# ----------------------------------------------------------------------------
# Indivíduo
# ----------------------------------------------------------------------------
@dataclass
class Individual:
    prompt: str
    f_cost: float = float("inf")   # custo: nº de tokens do prompt (minimizar)
    f_error: float = float("inf")  # erro: 1 - acurácia (minimizar)
    accuracy: float = 0.0          # guardado para relatório
    n_tokens: int = 0              # guardado para relatório
    rank: int = 0                  # frente de não-dominância (NSGA-II)
    crowding: float = 0.0          # distância de crowding (NSGA-II)
    origin: str = "seed"           # "seed" | "offspring" — rastreabilidade
    meta: dict = field(default_factory=dict)

    @property
    def objectives(self) -> tuple[float, float]:
        return (self.f_cost, self.f_error)


# ----------------------------------------------------------------------------
# Dominância de Pareto (minimização de ambos os objetivos)
# ----------------------------------------------------------------------------
def dominates(a: Individual, b: Individual) -> bool:
    """a domina b se a é <= em todos os objetivos e < em pelo menos um."""
    a1, a2 = a.objectives
    b1, b2 = b.objectives
    return (a1 <= b1 and a2 <= b2) and (a1 < b1 or a2 < b2)


def fast_non_dominated_sort(pop: list[Individual]) -> list[list[Individual]]:
    """Ordenação rápida por não-dominância (Deb et al., 2002). Atribui .rank."""
    fronts: list[list[Individual]] = [[]]
    S: dict[int, list[int]] = {}
    n: dict[int, int] = {}
    for i, p in enumerate(pop):
        S[i] = []
        n[i] = 0
        for j, q in enumerate(pop):
            if i == j:
                continue
            if dominates(p, q):
                S[i].append(j)
            elif dominates(q, p):
                n[i] += 1
        if n[i] == 0:
            p.rank = 0
            fronts[0].append(p)
    k = 0
    idx = {id(p): i for i, p in enumerate(pop)}
    while fronts[k]:
        nxt: list[Individual] = []
        for p in fronts[k]:
            for j in S[idx[id(p)]]:
                n[j] -= 1
                if n[j] == 0:
                    pop[j].rank = k + 1
                    nxt.append(pop[j])
        k += 1
        fronts.append(nxt)
    fronts.pop()  # remove última frente vazia
    return fronts


def crowding_distance(front: list[Individual]) -> None:
    """Distância de crowding de uma frente. Atribui .crowding (in-place)."""
    m = len(front)
    if m == 0:
        return
    for p in front:
        p.crowding = 0.0
    for obj_index in range(2):  # dois objetivos
        front.sort(key=lambda p: p.objectives[obj_index])
        lo = front[0].objectives[obj_index]
        hi = front[-1].objectives[obj_index]
        front[0].crowding = float("inf")
        front[-1].crowding = float("inf")
        span = hi - lo
        if span == 0:
            continue
        for i in range(1, m - 1):
            prev_o = front[i - 1].objectives[obj_index]
            next_o = front[i + 1].objectives[obj_index]
            front[i].crowding += (next_o - prev_o) / span


def nsga2_select(combined: list[Individual], n: int) -> list[Individual]:
    """Seleção elitista NSGA-II: melhores frentes + crowding como desempate."""
    fronts = fast_non_dominated_sort(combined)
    selected: list[Individual] = []
    for front in fronts:
        crowding_distance(front)
        if len(selected) + len(front) <= n:
            selected.extend(front)
        else:
            front.sort(key=lambda p: p.crowding, reverse=True)
            selected.extend(front[: n - len(selected)])
            break
    return selected


def binary_tournament(a: Individual, b: Individual) -> Individual:
    """Torneio binário por (rank menor, crowding maior)."""
    if a.rank < b.rank:
        return a
    if b.rank < a.rank:
        return b
    return a if a.crowding >= b.crowding else b


def pareto_front(pop: list[Individual]) -> list[Individual]:
    """Primeira frente de não-dominância (soluções Pareto-ótimas da população)."""
    fronts = fast_non_dominated_sort(list(pop))
    return fronts[0] if fronts else []


# ----------------------------------------------------------------------------
# Hipervolume 2D (minimização) — métrica principal de comparação
# ----------------------------------------------------------------------------
def hypervolume_2d(points: list[tuple[float, float]],
                   ref: tuple[float, float]) -> float:
    """
    Hipervolume dominado por `points` em relação ao ponto de referência `ref`,
    para um problema de MINIMIZAÇÃO em 2 objetivos.

    `ref` deve ser um ponto pior (maior) que todos em ambos os objetivos.
    Pontos que não são dominados em relação a ref são filtrados. Recomenda-se
    passar objetivos NORMALIZADOS (ver normalize_objectives) para que o HV seja
    comparável entre execuções e entre métodos.
    """
    ra, rb = ref
    # mantém só pontos melhores que a referência nos dois eixos
    pts = [(a, b) for (a, b) in points if a < ra and b < rb]
    if not pts:
        return 0.0
    # filtra para o conjunto não-dominado
    nd: list[tuple[float, float]] = []
    for p in pts:
        if not any((q[0] <= p[0] and q[1] <= p[1]) and q != p for q in pts):
            nd.append(p)
    # remove duplicatas mantendo não-dominados
    nd = sorted(set(nd), key=lambda p: (p[0], p[1]))
    # ordena por 1º objetivo ascendente (então 2º é descendente numa frente ND)
    nd.sort(key=lambda p: p[0])
    hv = (ra - nd[0][0]) * (rb - nd[0][1])
    for i in range(1, len(nd)):
        hv += (ra - nd[i][0]) * (nd[i - 1][1] - nd[i][1])
    return hv


def normalize_objectives(points: list[tuple[float, float]],
                         cost_max: float,
                         error_max: float = 1.0) -> list[tuple[float, float]]:
    """Normaliza (custo, erro) para ~[0,1]. error já é 0..1; custo / cost_max."""
    out = []
    for c, e in points:
        out.append((min(c / cost_max, 1.0), min(e / error_max, 1.0)))
    return out


# ----------------------------------------------------------------------------
# Avaliação de respostas numéricas (GSM8K) — exact match
# ----------------------------------------------------------------------------
_NUM_RE = re.compile(r"-?\d[\d.,]*")


def extract_final_answer(text: str) -> str | None:
    """
    Extrai a resposta numérica final de uma saída de modelo, de forma
    determinística. Procura padrões comuns ("resposta: X", "####X") e, como
    fallback, usa o último número da string. Retorna string normalizada ou None.
    """
    if not text:
        return None
    t = text.strip()
    # padrão estilo GSM8K "#### 42"
    m = re.search(r"####\s*(-?\d[\d.,]*)", t)
    if m:
        return _canon_number(m.group(1))
    # "resposta final/resposta/answer é/: X"
    m = re.search(r"(?:resposta(?:\s+final)?|answer)\s*(?:é|:|=)?\s*(-?\d[\d.,]*)",
                  t, flags=re.IGNORECASE)
    if m:
        return _canon_number(m.group(1))
    # fallback: último número que aparece
    nums = _NUM_RE.findall(t)
    if nums:
        return _canon_number(nums[-1])
    return None


def _canon_number(s: str) -> str:
    """Canoniza um número textual (pt-BR e en): trata separador de milhar e
    decimal de forma robusta. Ex.: '1.250'->'1250', '1.25'->'1.25',
    '1.250,50'->'1250.5', '1,250'->'1250'."""
    if s is None:
        return None
    s = s.strip().rstrip(".,")
    neg = s.startswith("-")
    s = s.lstrip("+-").strip()
    if not s:
        return s
    has_dot, has_com = "." in s, "," in s
    if has_dot and has_com:
        # o separador mais à direita é o decimal; o outro é milhar
        if s.rfind(".") > s.rfind(","):      # en: 1,250.50
            s = s.replace(",", "")
        else:                                 # pt: 1.250,50
            s = s.replace(".", "").replace(",", ".")
    elif has_com:
        if s.count(",") == 1 and len(s.split(",")[-1]) in (1, 2):
            s = s.replace(",", ".")           # decimal
        else:
            s = s.replace(",", "")            # milhar
    elif has_dot:
        if s.count(".") == 1 and len(s.split(".")[-1]) in (1, 2):
            pass                              # decimal (mantém)
        else:
            s = s.replace(".", "")            # milhar
    try:
        f = float(s)
        if neg:
            f = -f
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return ("-" if neg else "") + s


def exact_match(prediction: str, gold: str) -> bool:
    """Compara resposta prevista x gabarito após canonização numérica."""
    p = extract_final_answer(prediction)
    g = _canon_number(gold) if gold is not None else None
    if p is None or g is None:
        return False
    return p == g
