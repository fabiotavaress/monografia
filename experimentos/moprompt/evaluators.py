"""
Avaliadores: dado um prompt e um conjunto de problemas, retornam (acurácia, nº
médio de tokens do prompt). A acurácia usa exact-match da resposta numérica final.

Interface comum `Evaluator.evaluate(prompt, dataset) -> (accuracy, n_tokens)`.

Implementações:
  - GemmaEvaluator: modelo local via transformers (precisa de GPU p/ ser viável).
  - MaritacaEvaluator: Sabiazinho-3 via API da Maritaca (requer MARITACA_API_KEY).
  - MockEvaluator: offline, SEM custo — pontua prompts por heurística sintética.

`dataset` é uma lista de dicts: {"pergunta": str, "resposta": str}.
"""
from __future__ import annotations
import os
import random
import re
from .core import exact_match


def count_tokens(text: str, tokenizer=None) -> int:
    """Conta tokens. Usa o tokenizer do modelo quando disponível; senão, aproxima
    por palavras (fallback só para o modo mock/offline)."""
    if tokenizer is not None:
        return len(tokenizer.encode(text))
    return len(re.findall(r"\w+|[^\w\s]", text))


class Evaluator:
    def evaluate(self, prompt: str, dataset: list[dict]) -> tuple[float, int]:
        raise NotImplementedError


class GemmaEvaluator(Evaluator):
    """Gemma-2B local (Hugging Face transformers). Recomendado rodar em GPU."""
    def __init__(self, model_name: str = "google/gemma-2-2b-it",
                 max_new_tokens: int = 160, device: str | None = None):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_new_tokens = max_new_tokens

    def _generate(self, text: str) -> str:
        import torch
        msgs = [{"role": "user", "content": text}]
        enc = self.tok.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt",
            return_dict=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        input_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                      do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][input_len:], skip_special_tokens=True)

    def evaluate(self, prompt: str, dataset: list[dict]) -> tuple[float, int]:
        n_tokens = count_tokens(prompt, self.tok)
        correct = 0
        for ex in dataset:
            text = prompt.replace("{pergunta}", ex["pergunta"])
            pred = self._generate(text)
            if exact_match(pred, ex["resposta"]):
                correct += 1
        acc = correct / len(dataset) if dataset else 0.0
        return acc, n_tokens


class MaritacaEvaluator(Evaluator):
    """Sabiazinho-3 via API da Maritaca (compatível com o SDK da OpenAI)."""
    def __init__(self, model: str = "sabiazinho-3", max_tokens: int = 512):
        from openai import OpenAI
        key = os.environ.get("MARITACA_API_KEY")
        if not key:
            raise RuntimeError("Defina MARITACA_API_KEY no ambiente (.env).")
        self.client = OpenAI(api_key=key,
                             base_url="https://chat.maritaca.ai/api")
        self.model = model
        self.max_tokens = max_tokens
        try:  # tokenizer aproximado p/ contagem (tiktoken), se disponível
            import tiktoken
            self._enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._enc = None

    def _count(self, text: str) -> int:
        if self._enc is not None:
            return len(self._enc.encode(text))
        return count_tokens(text)

    def evaluate(self, prompt: str, dataset: list[dict]) -> tuple[float, int]:
        n_tokens = self._count(prompt)
        correct = 0
        for ex in dataset:
            text = prompt.replace("{pergunta}", ex["pergunta"])
            resp = self.client.chat.completions.create(
                model=self.model, max_tokens=self.max_tokens,
                messages=[{"role": "user", "content": text}])
            pred = resp.choices[0].message.content
            if exact_match(pred, ex["resposta"]):
                correct += 1
        acc = correct / len(dataset) if dataset else 0.0
        return acc, n_tokens


class MockEvaluator(Evaluator):
    """Avaliador sintético, offline e determinístico.

    Dá uma acurácia plausível em função de heurísticas (presença de 'passo a
    passo', exemplos, comprimento) + ruído reprodutível, e conta tokens por
    palavras. NÃO produz resultados científicos — serve só para validar o
    pipeline e os gráficos sem gastar API.
    """
    def __init__(self, seed: int = 0):
        self.seed = seed

    def evaluate(self, prompt: str, dataset: list[dict]) -> tuple[float, int]:
        n_tokens = count_tokens(prompt)
        p = prompt.lower()
        score = 0.35
        if "passo a passo" in p or "etapa" in p:
            score += 0.20
        if "exemplo" in p or "p:" in p:
            score += 0.15
        if "resposta" in p:
            score += 0.08
        # prompts muito longos saturam; muito curtos perdem capacidade
        score += max(0.0, 0.15 - abs(n_tokens - 40) * 0.002)
        rng = random.Random(f"{self.seed}:{prompt}")
        score += rng.uniform(-0.05, 0.05)
        acc = max(0.0, min(1.0, score))
        return acc, n_tokens


def make_evaluator(provider: str, **kw) -> Evaluator:
    provider = (provider or "mock").lower()
    if provider == "gemma":
        return GemmaEvaluator(**{k: v for k, v in kw.items()
                                 if k in ("model_name", "max_new_tokens", "device")})
    if provider == "maritaca":
        return MaritacaEvaluator(**{k: v for k, v in kw.items()
                                    if k in ("model", "max_tokens")})
    if provider == "mock":
        return MockEvaluator(**{k: v for k, v in kw.items() if k == "seed"})
    raise ValueError(f"Avaliador desconhecido: {provider}")
