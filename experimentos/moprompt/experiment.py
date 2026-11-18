"""
Orquestração dos experimentos.

  - run_moprompt: ciclo evolutivo multi-objetivo (NSGA-II) — Algoritmo 3.1 da
    monografia.
  - run_evoprompt: baseline mono-objetivo (maximiza acurácia; desempate por
    menos tokens) — referência para comparação.

Ambos registram, por geração, a população avaliada e o hipervolume, salvando
tudo em JSON/CSV para posterior geração de tabelas e gráficos.
"""
from __future__ import annotations
import json
import os
import random

from .core import (Individual, nsga2_select, binary_tournament, pareto_front,
                   fast_non_dominated_sort, crowding_distance,
                   hypervolume_2d, normalize_objectives)


# ----------------------------------------------------------------------------
# Avaliação -> preenche objetivos de um indivíduo
# ----------------------------------------------------------------------------
def _evaluate_individual(ind: Individual, evaluator, dataset) -> Individual:
    acc, n_tokens = evaluator.evaluate(ind.prompt, dataset)
    ind.accuracy = acc
    ind.n_tokens = n_tokens
    ind.f_cost = float(n_tokens)
    ind.f_error = 1.0 - acc
    return ind


def _hv(pop, cost_max, ref=(1.1, 1.1)) -> float:
    pts = [(p.f_cost, p.f_error) for p in pop]
    norm = normalize_objectives(pts, cost_max=cost_max, error_max=1.0)
    return hypervolume_2d(norm, ref=ref)


def _snapshot(pop) -> list[dict]:
    return [{"prompt": p.prompt, "accuracy": round(p.accuracy, 4),
             "n_tokens": p.n_tokens, "f_cost": p.f_cost,
             "f_error": round(p.f_error, 4), "rank": p.rank,
             "origin": p.origin} for p in pop]


# ----------------------------------------------------------------------------
# MOPrompt (NSGA-II)
# ----------------------------------------------------------------------------
def run_moprompt(seed_prompts, operator, evaluator, dev_set,
                 pop_size=10, generations=10, cost_max=200.0,
                 seed=0, log=print):
    rng = random.Random(seed)

    # população inicial (completa/trunca para pop_size)
    seeds = list(seed_prompts)
    while len(seeds) < pop_size:
        seeds.append(rng.choice(seed_prompts))
    pop = [Individual(prompt=s, origin="seed") for s in seeds[:pop_size]]
    for ind in pop:
        _evaluate_individual(ind, evaluator, dev_set)
    fronts = fast_non_dominated_sort(pop)
    for fr in fronts:
        crowding_distance(fr)

    history = [{"generation": 0, "hypervolume": _hv(pop, cost_max),
                "population": _snapshot(pop)}]
    log(f"[MOPrompt] G0  HV={history[0]['hypervolume']:.4f}  "
        f"melhor_acc={max(p.accuracy for p in pop):.3f}")

    for g in range(1, generations + 1):
        offspring = []
        while len(offspring) < pop_size:
            pa = binary_tournament(rng.choice(pop), rng.choice(pop))
            pb = binary_tournament(rng.choice(pop), rng.choice(pop))
            child_prompt = operator.generate(pa.prompt, pb.prompt)
            child = Individual(prompt=child_prompt, origin="offspring")
            _evaluate_individual(child, evaluator, dev_set)
            offspring.append(child)
        combined = pop + offspring
        pop = nsga2_select(combined, pop_size)
        hv = _hv(pop, cost_max)
        history.append({"generation": g, "hypervolume": hv,
                        "population": _snapshot(pop)})
        log(f"[MOPrompt] G{g}  HV={hv:.4f}  "
            f"melhor_acc={max(p.accuracy for p in pop):.3f}  "
            f"min_tokens={min(p.n_tokens for p in pop)}")

    front = pareto_front(pop)
    return {"method": "MOPrompt", "seed": seed,
            "pareto_front": _snapshot(front),
            "final_population": _snapshot(pop),
            "history": history}


# ----------------------------------------------------------------------------
# EvoPrompt (baseline mono-objetivo)
# ----------------------------------------------------------------------------
def run_evoprompt(seed_prompts, operator, evaluator, dev_set,
                  pop_size=10, generations=10, cost_max=200.0,
                  seed=0, log=print):
    rng = random.Random(seed)
    seeds = list(seed_prompts)
    while len(seeds) < pop_size:
        seeds.append(rng.choice(seed_prompts))
    pop = [Individual(prompt=s, origin="seed") for s in seeds[:pop_size]]
    for ind in pop:
        _evaluate_individual(ind, evaluator, dev_set)

    def key(p):  # maximiza acurácia; desempata por MENOS tokens
        return (-p.accuracy, p.n_tokens)

    history = [{"generation": 0,
                "best_accuracy": max(p.accuracy for p in pop),
                "population": _snapshot(pop)}]
    log(f"[EvoPrompt] G0  melhor_acc={history[0]['best_accuracy']:.3f}")

    for g in range(1, generations + 1):
        offspring = []
        while len(offspring) < pop_size:
            pa = rng.choice(pop)
            pb = rng.choice(pop)
            child = Individual(prompt=operator.generate(pa.prompt, pb.prompt),
                               origin="offspring")
            _evaluate_individual(child, evaluator, dev_set)
            offspring.append(child)
        combined = pop + offspring
        combined.sort(key=key)
        pop = combined[:pop_size]
        best = max(p.accuracy for p in pop)
        history.append({"generation": g, "best_accuracy": best,
                        "population": _snapshot(pop)})
        log(f"[EvoPrompt] G{g}  melhor_acc={best:.3f}  "
            f"tokens_melhor={min(pop, key=key).n_tokens}")

    best = min(pop, key=key)
    return {"method": "EvoPrompt", "seed": seed,
            "best": _snapshot([best])[0],
            "final_population": _snapshot(pop),
            "history": history}


# ----------------------------------------------------------------------------
# Avaliação final na partição de TESTE
# ----------------------------------------------------------------------------
def evaluate_on_test(snapshots, evaluator, test_set):
    """Reavalia uma lista de prompts (dicts com 'prompt') na partição de teste."""
    out = []
    for s in snapshots:
        acc, n_tokens = evaluator.evaluate(s["prompt"], test_set)
        out.append({**s, "test_accuracy": round(acc, 4),
                    "test_tokens": n_tokens, "test_error": round(1 - acc, 4)})
    return out


def save_results(result: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
