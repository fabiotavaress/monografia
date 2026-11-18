"""
Preparo da base de dados: subconjunto do GSM8K em português.

Estratégias suportadas:
  1) Carregar de um arquivo local JSONL (campos: pergunta, resposta).
  2) Baixar o GSM8K via Hugging Face `datasets` e (opcionalmente) traduzir os
     enunciados para o português com o operador LLM (custa chamadas de API).
  3) Amostra embutida minúscula (SAMPLE_PT) para o smoke test offline.

O conjunto é dividido em partições DEV (cálculo de fitness na evolução) e
TEST (avaliação final da fronteira), de forma disjunta e com semente fixa.
"""
from __future__ import annotations
import json
import os
import random


# Amostra embutida (pt-BR) só para o smoke test — NÃO é o dataset do experimento.
SAMPLE_PT = [
    {"pergunta": "A Ana tinha 3 caixas com 4 lápis cada. Quantos lápis ela tem?", "resposta": "12"},
    {"pergunta": "Um livro tem 120 páginas. João leu 45. Quantas faltam?", "resposta": "75"},
    {"pergunta": "Se 1 kg de arroz custa R$6, quanto custam 3 kg?", "resposta": "18"},
    {"pergunta": "Uma turma tem 28 alunos; 13 são meninas. Quantos são meninos?", "resposta": "15"},
    {"pergunta": "Pedro corre 5 km por dia. Quantos km em uma semana?", "resposta": "35"},
    {"pergunta": "Um produto de R$80 teve 25% de desconto. Qual o preço final?", "resposta": "60"},
    {"pergunta": "Há 6 mesas com 4 cadeiras cada. Quantas cadeiras no total?", "resposta": "24"},
    {"pergunta": "Maria tinha R$50, gastou R$18 e R$12. Quanto sobrou?", "resposta": "20"},
    {"pergunta": "Um tanque com 200 L perde 15 L por hora. Quanto resta após 4 h?", "resposta": "140"},
    {"pergunta": "Cada pacote tem 8 biscoitos. Quantos há em 5 pacotes e meio?", "resposta": "44"},
]


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_from_gsm8k(n: int = 60, translate: bool = False,
                     operator=None, seed: int = 42) -> list[dict]:
    """Baixa GSM8K (split test), amostra n problemas e extrai o gabarito numérico.
    Se translate=True e um `operator` (LLM) for dado, traduz os enunciados p/ PT.
    """
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    rows = []
    for i in idx[:n]:
        ex = ds[i]
        q = ex["question"]
        # gabarito do GSM8K vem após "#### "
        gold = ex["answer"].split("####")[-1].strip().replace(",", "")
        if translate and operator is not None:
            q = _translate(operator, q)
        rows.append({"pergunta": q, "resposta": gold})
    return rows


def _translate(operator, text_en: str) -> str:
    """Tradução EN->PT reutilizando o operador gerador (grátis no modelo local;
    1 chamada de API no OpenAI). Faz fallback para o texto original se não houver
    como traduzir."""
    # modelo local expõe .translate (grátis)
    if hasattr(operator, "translate"):
        try:
            return operator.translate(text_en)
        except Exception:
            return text_en
    # operador OpenAI expõe .client
    client = getattr(operator, "client", None)
    model = getattr(operator, "model", "gpt-4o-mini")
    if client is None:
        return text_en
    resp = client.chat.completions.create(
        model=model, temperature=0,
        messages=[{"role": "system", "content": "Traduza para português do Brasil, preservando todos os números. Responda só com a tradução."},
                  {"role": "user", "content": text_en}])
    return resp.choices[0].message.content.strip()


def split_dev_test(rows: list[dict], dev_size: int, seed: int = 42):
    """Particiona em DEV/TEST disjuntos com semente fixa."""
    data = list(rows)
    random.Random(seed).shuffle(data)
    dev = data[:dev_size]
    test = data[dev_size:]
    return dev, test
