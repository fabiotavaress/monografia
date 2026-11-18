#!/usr/bin/env python3
"""
Runner principal do experimento MOPrompt.

Exemplos:
  # Teste offline (grátis, valida tudo, NÃO é resultado científico):
  python run.py --operator mock --evaluator mock --seeds 1,2,3 --out resultados/mock

  # Experimento real no Colab (GPU p/ Gemma) com suas chaves no ambiente:
  python run.py --operator openai --evaluator gemma \
      --dataset data/gsm8k_pt.jsonl --dev-size 30 \
      --pop 10 --gen 10 --seeds 1,2,3 --out resultados/gemma

  # Avaliador Sabiazinho-3 (Maritaca):
  python run.py --operator openai --evaluator maritaca \
      --dataset data/gsm8k_pt.jsonl --seeds 1,2,3 --out resultados/sabiazinho

As chaves de API são lidas do ambiente (OPENAI_API_KEY, MARITACA_API_KEY) ou de
um arquivo .env — NUNCA ficam no código.
"""
from __future__ import annotations
import argparse
import os
import sys
import statistics

from moprompt.seeds import initial_prompts
from moprompt.operators import make_operator
from moprompt.evaluators import make_evaluator
from moprompt.data import SAMPLE_PT, load_jsonl, split_dev_test
from moprompt.experiment import (run_moprompt, run_evoprompt, evaluate_on_test,
                                 save_results)


def load_dotenv(path=".env"):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main():
    ap = argparse.ArgumentParser(description="Experimento MOPrompt")
    ap.add_argument("--operator", default="mock",
                    choices=["mock", "openai", "local"])
    ap.add_argument("--gen-model", default="Qwen/Qwen2.5-3B-Instruct",
                    help="modelo do gerador quando --operator local")
    ap.add_argument("--evaluator", default="mock",
                    choices=["mock", "gemma", "maritaca"])
    ap.add_argument("--dataset", default=None,
                    help="JSONL com {pergunta,resposta}; omita p/ usar amostra embutida")
    ap.add_argument("--strategy", default="mixed",
                    choices=["zero_shot", "few_shot", "mixed"])
    ap.add_argument("--pop", type=int, default=10)
    ap.add_argument("--gen", type=int, default=10)
    ap.add_argument("--dev-size", type=int, default=5)
    ap.add_argument("--cost-max", type=float, default=200.0,
                    help="normalização do custo (tokens) p/ o hipervolume")
    ap.add_argument("--seeds", default="1,2,3",
                    help="sementes separadas por vírgula (repetições independentes)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--out", default="resultados/run")
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()

    load_dotenv()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    # ---- dados ----
    rows = load_jsonl(args.dataset) if args.dataset else list(SAMPLE_PT)
    if not args.dataset:
        print("[aviso] usando a amostra embutida (SAMPLE_PT) — só para teste. "
              "Para o experimento real, passe --dataset data/gsm8k_pt.jsonl")
    dev, test = split_dev_test(rows, dev_size=args.dev_size, seed=42)
    if not test:
        test = dev
    print(f"[dados] total={len(rows)}  dev={len(dev)}  test={len(test)}")

    seed_prompts = initial_prompts(args.strategy)
    os.makedirs(args.out, exist_ok=True)

    # modelos construídos UMA vez (economiza memória/tempo na GPU)
    op_kw = {}
    if args.operator == "openai":
        op_kw = {"temperature": args.temperature}
    elif args.operator == "local":
        op_kw = {"temperature": args.temperature, "model_name": args.gen_model}
    operator = make_operator(args.operator, seed=1, **op_kw)
    evaluator = make_evaluator(args.evaluator, seed=1)

    mo_hvs, base_accs = [], []
    for sd in seeds:
        print(f"\n===== SEMENTE {sd} — MOPrompt =====")
        mo = run_moprompt(seed_prompts, operator, evaluator, dev,
                          pop_size=args.pop, generations=args.gen,
                          cost_max=args.cost_max, seed=sd)
        mo["pareto_front_test"] = evaluate_on_test(mo["pareto_front"],
                                                   evaluator, test)
        save_results(mo, f"{args.out}/moprompt_seed{sd}.json")
        mo_hvs.append(mo["history"][-1]["hypervolume"])

        if not args.no_baseline:
            print(f"===== SEMENTE {sd} — EvoPrompt (baseline) =====")
            base = run_evoprompt(seed_prompts, operator, evaluator, dev,
                                 pop_size=args.pop, generations=args.gen,
                                 cost_max=args.cost_max, seed=sd)
            base["best_test"] = evaluate_on_test([base["best"]], evaluator,
                                                 test)[0]
            save_results(base, f"{args.out}/evoprompt_seed{sd}.json")
            base_accs.append(base["best_test"]["test_accuracy"])

    print("\n===== RESUMO =====")
    if mo_hvs:
        print(f"MOPrompt  hipervolume final: média={statistics.mean(mo_hvs):.4f}"
              + (f"  dp={statistics.pstdev(mo_hvs):.4f}" if len(mo_hvs) > 1 else ""))
    if base_accs:
        print(f"EvoPrompt acurácia(teste):   média={statistics.mean(base_accs):.4f}"
              + (f"  dp={statistics.pstdev(base_accs):.4f}" if len(base_accs) > 1 else ""))
    print(f"\nResultados salvos em: {args.out}/")
    print("Gere tabelas/gráficos com:  python report.py --in " + args.out)


if __name__ == "__main__":
    sys.exit(main())
