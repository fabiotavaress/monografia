# Experimentação prática — MOPrompt (TCC II)

Código completo para **executar os experimentos da Monografia II** e gerar os
dados reais (tabelas e gráficos) do capítulo de Experimentação Prática.

Implementa o que está descrito na metodologia (Cap. 3):
- **MOPrompt**: ciclo evolutivo multi-objetivo (NSGA-II) — Algoritmo 3.1;
- **operador semântico** (crossover+mutação) via **GPT-4o mini**;
- **avaliadores**: **Gemma-2B** (local/Colab) e **Sabiazinho-3** (API Maritaca);
- **baseline** mono-objetivo (**EvoPrompt**);
- **métricas**: acurácia *exact-match*, tokens e **hipervolume**;
- partições **dev/test**, múltiplas **sementes**.

> ⚠️ **Sobre os resultados:** os números têm que vir de uma execução real sua.
> O modo `mock` (abaixo) só valida o pipeline — **não** é resultado científico e
> não deve ir para a monografia.

---

## 0. Teste rápido offline (grátis, sem chave, sem GPU)

Confirma que tudo funciona antes de gastar API:

```bash
python3 smoke_test.py
python3 run.py --operator mock --evaluator mock --seeds 1,2,3 --out resultados/mock
python3 report.py --in resultados/mock
```

## 1. Preparar o ambiente (recomendado: Google Colab com GPU)

No Colab (`Ambiente de execução → Alterar tipo → GPU T4`), em uma célula:

```python
!pip install -r requirements.txt
import os
os.environ["OPENAI_API_KEY"]  = "SUA_CHAVE_OPENAI"     # não compartilhe
os.environ["MARITACA_API_KEY"] = "SUA_CHAVE_MARITACA"  # não compartilhe
```

Localmente, em vez disso: `cp .env.example .env` e edite o `.env`.

## 2. Preparar a base GSM8K em português

```bash
python3 -c "from moprompt.data import build_from_gsm8k, save_jsonl; \
from moprompt.operators import make_operator; \
op=make_operator('openai'); \
rows=build_from_gsm8k(n=60, translate=True, operator=op); \
save_jsonl(rows,'data/gsm8k_pt.jsonl'); print('salvo', len(rows))"
```

Já tem uma versão em português? Basta um JSONL com linhas
`{"pergunta": "...", "resposta": "42"}` em `data/gsm8k_pt.jsonl`.

## 3. Rodar o experimento real

```bash
# Avaliador Gemma-2B (precisa de GPU):
python3 run.py --operator openai --evaluator gemma \
    --dataset data/gsm8k_pt.jsonl --dev-size 30 \
    --pop 10 --gen 10 --seeds 1,2,3 --out resultados/gemma

# Avaliador Sabiazinho-3 (API Maritaca):
python3 run.py --operator openai --evaluator maritaca \
    --dataset data/gsm8k_pt.jsonl --dev-size 30 \
    --pop 10 --gen 10 --seeds 1,2,3 --out resultados/sabiazinho
```

## 4. Gerar tabelas e gráficos para a monografia

```bash
python3 report.py --in resultados/gemma
python3 report.py --in resultados/sabiazinho
```

Isso cria, em `resultados/<...>/relatorio/`:
`tabela_comparativo.tex`, `tabela_fronteira.tex`, `pareto.png`, `hipervolume.png`.

**Me mande esses arquivos (ou o terminal com o RESUMO NUMÉRICO)** que eu escrevo o
texto do capítulo de Experimentação Prática em cima dos seus números reais.

---

## Estimativa de custo e tempo (ordem de grandeza)

Por execução (semente): `pop × gen = 100` prompts-filho, cada um avaliado em
`dev-size` problemas. Com `dev-size=30` e 3 sementes ≈ **~9 mil avaliações** por
avaliador, **+ ~300 chamadas** ao gerador (GPT-4o mini).

- **GPT-4o mini** (gerador): prompts curtos → custo baixo, tipicamente **poucos
  dólares** no total. Confira os preços atuais na sua conta.
- **Sabiazinho-3** (Maritaca): idem, modelo pequeno/barato — confira o preço.
- **Gemma-2B**: roda **grátis** no Colab (GPU), mas é o passo mais lento.

👉 **Dica para baratear o piloto:** comece com `--dev-size 10 --seeds 1 --gen 5`
para medir custo/tempo reais e só então escale para a configuração final.

## Estrutura

```
experimentos/
├── moprompt/
│   ├── core.py         # NSGA-II, hipervolume, exact-match (sem dependências)
│   ├── seeds.py        # prompts-semente de CoT (pt-BR)
│   ├── operators.py    # operador semântico (OpenAI / mock)
│   ├── evaluators.py   # Gemma / Maritaca / mock
│   ├── data.py         # GSM8K-PT, partições dev/test
│   └── experiment.py   # ciclos MOPrompt e EvoPrompt
├── run.py              # executa os experimentos
├── report.py           # gera tabelas .tex e gráficos .png
├── smoke_test.py       # teste offline do motor
├── requirements.txt
└── .env.example
```
