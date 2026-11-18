"""
Smoke test OFFLINE (sem API, sem GPU, sem dependências externas).

Valida o pipeline completo usando operador e avaliador "mock":
  - população inicial, ciclo evolutivo NSGA-II, seleção;
  - cálculo de hipervolume por geração;
  - baseline EvoPrompt;
  - extração de resposta / exact-match.

NÃO produz resultados científicos — só confirma que o motor funciona antes de
você gastar qualquer centavo de API. Rode: python smoke_test.py
"""
from moprompt.core import (extract_final_answer, exact_match, hypervolume_2d,
                           normalize_objectives)
from moprompt.seeds import initial_prompts
from moprompt.operators import make_operator
from moprompt.evaluators import make_evaluator
from moprompt.data import SAMPLE_PT
from moprompt.experiment import run_moprompt, run_evoprompt, evaluate_on_test


def test_answer_extraction():
    assert extract_final_answer("...logo, Resposta: 42") == "42"
    assert extract_final_answer("o total é #### 1.250", ) == "1250"
    assert extract_final_answer("portanto 18 reais no final") == "18"
    assert exact_match("a resposta final é 75", "75") is True
    assert exact_match("acho que é 10", "12") is False
    print("OK  extração de resposta / exact-match")


def test_hypervolume():
    # frente melhor (mais perto da origem) deve ter HV maior que frente pior
    good = normalize_objectives([(20, 0.2), (40, 0.1)], cost_max=200)
    bad = normalize_objectives([(60, 0.5), (80, 0.4)], cost_max=200)
    hv_good = hypervolume_2d(good, ref=(1.1, 1.1))
    hv_bad = hypervolume_2d(bad, ref=(1.1, 1.1))
    assert hv_good > hv_bad, (hv_good, hv_bad)
    print(f"OK  hipervolume  (bom={hv_good:.4f} > ruim={hv_bad:.4f})")


def test_evolution():
    op = make_operator("mock", seed=1)
    ev = make_evaluator("mock", seed=1)
    seeds = initial_prompts("mixed")
    res = run_moprompt(seeds, op, ev, SAMPLE_PT, pop_size=10, generations=10,
                       seed=1, log=lambda *_: None)
    hv0 = res["history"][0]["hypervolume"]
    hvN = res["history"][-1]["hypervolume"]
    front = res["pareto_front"]
    assert len(front) >= 1
    # a evolução não deve PIORAR o hipervolume (seleção elitista)
    assert hvN >= hv0 - 1e-9, (hv0, hvN)
    print(f"OK  MOPrompt  HV: G0={hv0:.4f} -> G10={hvN:.4f}  "
          f"(|fronteira|={len(front)})")

    base = run_evoprompt(seeds, op, ev, SAMPLE_PT, pop_size=10, generations=10,
                         seed=1, log=lambda *_: None)
    assert "best" in base
    print(f"OK  EvoPrompt  melhor_acc={base['best']['accuracy']:.3f}  "
          f"tokens={base['best']['n_tokens']}")

    tested = evaluate_on_test(front, ev, SAMPLE_PT)
    assert all("test_accuracy" in t for t in tested)
    print(f"OK  avaliação na partição de teste ({len(tested)} prompts)")


if __name__ == "__main__":
    print("=== SMOKE TEST (offline / mock) ===")
    test_answer_extraction()
    test_hypervolume()
    test_evolution()
    print("=== TODOS OS TESTES PASSARAM ===")
