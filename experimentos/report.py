#!/usr/bin/env python3
"""
Gera TABELAS LaTeX e GRÁFICOS a partir dos resultados salvos por run.py.

Saídas (em <in>/relatorio/):
  - tabela_comparativo.tex : MOPrompt vs EvoPrompt (acurácia, tokens, hipervolume)
  - tabela_fronteira.tex   : soluções da fronteira de Pareto (melhor semente)
  - pareto.png             : dispersão da fronteira (tokens x acurácia)
  - hipervolume.png        : hipervolume por geração

As tabelas são geradas em Python puro (rodam em qualquer lugar). Os gráficos
exigem matplotlib (instale com requirements.txt). Use estes arquivos direto na
monografia — eu escrevo o texto do capítulo em cima deles.
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import statistics


def _load(pattern):
    return [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(pattern))]


def _mean_sd(xs):
    if not xs:
        return (float("nan"), 0.0)
    return (statistics.mean(xs), statistics.pstdev(xs) if len(xs) > 1 else 0.0)


def build_tables(indir: str, outdir: str):
    mo = _load(f"{indir}/moprompt_seed*.json")
    base = _load(f"{indir}/evoprompt_seed*.json")
    if not mo:
        raise SystemExit(f"Nenhum resultado MOPrompt em {indir}/")

    # ---- métricas agregadas ----
    hv = [m["history"][-1]["hypervolume"] for m in mo]
    # Solução selecionada de forma JUSTA: a melhor no conjunto de DEV
    # (f["accuracy"]), com desempate por menos tokens; depois reporta-se o
    # desempenho dessa solução no TESTE. Isso espelha o critério usado no
    # baseline e evita o viés de "escolher o melhor já olhando o teste".
    mo_best_acc, mo_min_tok = [], []
    for m in mo:
        front = m.get("pareto_front_test", m["pareto_front"])
        sel = sorted(front, key=lambda f: (-f["accuracy"],
                     f.get("test_tokens", f["n_tokens"])))[0]
        mo_best_acc.append(sel.get("test_accuracy", sel["accuracy"]))
        mo_min_tok.append(sel.get("test_tokens", sel["n_tokens"]))
    base_acc = [b.get("best_test", b["best"]).get("test_accuracy",
                b["best"]["accuracy"]) for b in base] if base else []
    base_tok = [b.get("best_test", b["best"]).get("test_tokens",
                b["best"]["n_tokens"]) for b in base] if base else []

    hv_m, hv_s = _mean_sd(hv)
    ma_m, ma_s = _mean_sd(mo_best_acc)
    mt_m, mt_s = _mean_sd(mo_min_tok)
    ba_m, ba_s = _mean_sd(base_acc)
    bt_m, bt_s = _mean_sd(base_tok)

    def cell(m, s):
        return f"${m:.3f} \\pm {s:.3f}$" if s else f"${m:.3f}$"

    comp = r"""\begin{table}[H]
\centering
\caption{Comparação entre MOPrompt e o baseline EvoPrompt (média $\pm$ desvio-padrão sobre %d execuções).}
\label{tab:comparativo}
\small
\begin{tabular}{lccc}
\hline
\textbf{Abordagem} & \textbf{Acurácia (teste)} & \textbf{Tokens} & \textbf{Hipervolume} \\
\hline
EvoPrompt (mono-objetivo) & %s & %s & -- \\
MOPrompt (solução selecionada no \textit{dev}) & %s & %s & %s \\
\hline
\end{tabular}
\fonte{Elaborada pelo autor.}
\end{table}
""" % (len(mo), cell(ba_m, ba_s), cell(bt_m, bt_s),
       cell(ma_m, ma_s), cell(mt_m, mt_s), cell(hv_m, hv_s))

    # ---- tabela da fronteira (melhor semente por HV) ----
    best_m = max(mo, key=lambda m: m["history"][-1]["hypervolume"])
    front = best_m.get("pareto_front_test", best_m["pareto_front"])
    front = sorted(front, key=lambda f: f.get("test_tokens", f["n_tokens"]))
    rows = "\n".join(
        r"%d & %d & %.3f \\" % (
            i + 1, f.get("test_tokens", f["n_tokens"]),
            f.get("test_accuracy", f["accuracy"]))
        for i, f in enumerate(front))
    fr = r"""\begin{table}[H]
\centering
\caption{Soluções da fronteira de Pareto do MOPrompt (execução de maior hipervolume), ordenadas por custo.}
\label{tab:fronteira}
\small
\begin{tabular}{ccc}
\hline
\textbf{\#} & \textbf{Tokens} & \textbf{Acurácia (teste)} \\
\hline
%s
\hline
\end{tabular}
\fonte{Elaborada pelo autor.}
\end{table}
""" % rows

    os.makedirs(outdir, exist_ok=True)
    open(f"{outdir}/tabela_comparativo.tex", "w", encoding="utf-8").write(comp)
    open(f"{outdir}/tabela_fronteira.tex", "w", encoding="utf-8").write(fr)
    print(f"[ok] tabelas -> {outdir}/tabela_comparativo.tex, tabela_fronteira.tex")

    # resumo legível no terminal
    print("\n--- RESUMO NUMÉRICO (para conferência) ---")
    print(f"MOPrompt  hipervolume: {hv_m:.4f} ± {hv_s:.4f}")
    print(f"MOPrompt  melhor acurácia (teste): {ma_m:.3f} ± {ma_s:.3f}  "
          f"com {mt_m:.0f} tokens")
    if base_acc:
        print(f"EvoPrompt acurácia (teste): {ba_m:.3f} ± {ba_s:.3f}  "
              f"com {bt_m:.0f} tokens")
    return mo, base


def build_plots(indir: str, outdir: str, mo, base):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[aviso] matplotlib indisponível ({e}); pulando gráficos. "
              "Instale com: pip install -r requirements.txt")
        return

    best_m = max(mo, key=lambda m: m["history"][-1]["hypervolume"])
    front = best_m.get("pareto_front_test", best_m["pareto_front"])
    xs = [f.get("test_tokens", f["n_tokens"]) for f in front]
    ys = [f.get("test_accuracy", f["accuracy"]) for f in front]
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    xs = [xs[i] for i in order]; ys = [ys[i] for i in order]

    plt.figure(figsize=(5, 3.5))
    plt.plot(xs, ys, "o-", color="#2b6cb0", label="MOPrompt (fronteira)")
    if base:
        bt = [b.get("best_test", b["best"]).get("test_tokens", b["best"]["n_tokens"]) for b in base]
        ba = [b.get("best_test", b["best"]).get("test_accuracy", b["best"]["accuracy"]) for b in base]
        plt.scatter(bt, ba, marker="s", color="#c53030", label="EvoPrompt", zorder=5)
    plt.xlabel("Custo (tokens do prompt)"); plt.ylabel("Acurácia (teste)")
    plt.title("Fronteira de Pareto: acurácia x custo")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"{outdir}/pareto.png", dpi=160); plt.close()

    plt.figure(figsize=(5, 3.5))
    for m in mo:
        gs = [h["generation"] for h in m["history"]]
        hv = [h["hypervolume"] for h in m["history"]]
        plt.plot(gs, hv, alpha=0.6)
    plt.xlabel("Geração"); plt.ylabel("Hipervolume")
    plt.title("Evolução do hipervolume (MOPrompt)")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"{outdir}/hipervolume.png", dpi=160); plt.close()
    print(f"[ok] gráficos -> {outdir}/pareto.png, hipervolume.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="indir", required=True,
                    help="pasta com os JSONs do run.py")
    ap.add_argument("--out", dest="outdir", default=None)
    args = ap.parse_args()
    outdir = args.outdir or f"{args.indir}/relatorio"
    mo, base = build_tables(args.indir, outdir)
    build_plots(args.indir, outdir, mo, base)
    print(f"\nPronto. Use os .tex e .png de {outdir}/ na monografia.")


if __name__ == "__main__":
    main()
