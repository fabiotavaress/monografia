"""
Operador genético semântico (crossover + mutação em uma etapa), mediado por LLM.

Interface comum `SemanticOperator.generate(parent_a, parent_b) -> str`.

Implementações:
  - OpenAIOperator: usa a API da OpenAI (ex.: gpt-4o-mini). Requer OPENAI_API_KEY.
  - MockOperator: offline, determinístico, SEM custo — para testar o pipeline.
"""
from __future__ import annotations
import os
import random
import hashlib


OPERATOR_SYSTEM_PROMPT = (
    "Você é um otimizador de prompts de Chain-of-Thought. Recebe dois prompts-pais "
    "e deve gerar UM novo prompt-filho que combine as melhores heurísticas de "
    "raciocínio de ambos (crossover), introduzindo uma leve variação de vocabulário "
    "ou estrutura (mutação). O filho deve manter o marcador {pergunta}, preservar a "
    "coerência lógica da tarefa e, sempre que possível, ser mais CONCISO que os pais "
    "sem perder a capacidade de induzir raciocínio passo a passo. Responda APENAS com "
    "o texto do novo prompt, sem explicações."
)


class SemanticOperator:
    def generate(self, parent_a: str, parent_b: str) -> str:
        raise NotImplementedError


class OpenAIOperator(SemanticOperator):
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.8):
        from openai import OpenAI  # import tardio: só exige a lib se for usado
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("Defina OPENAI_API_KEY no ambiente (.env).")
        self.client = OpenAI(api_key=key)
        self.model = model
        self.temperature = temperature

    def generate(self, parent_a: str, parent_b: str) -> str:
        user = (f"PROMPT-PAI 1:\n{parent_a}\n\nPROMPT-PAI 2:\n{parent_b}\n\n"
                "Gere o PROMPT-FILHO.")
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": OPERATOR_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
        )
        child = resp.choices[0].message.content.strip()
        if "{pergunta}" not in child:  # garante o marcador
            child += "\n\n{pergunta}"
        return child


class LocalHFOperator(SemanticOperator):
    """Operador gerador usando um modelo ABERTO local (Hugging Face transformers),
    rodando na GPU grátis do Colab. Alternativa gratuita ao GPT-4o mini.

    Padrão: Qwen/Qwen2.5-3B-Instruct (aberto, não exige aceite de licença).
    """
    def __init__(self, model_name: str = "Qwen/Qwen2.5-3B-Instruct",
                 temperature: float = 0.8, max_new_tokens: int = 200):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def _chat(self, system: str, user: str, max_new_tokens: int | None = None,
              sample: bool = True) -> str:
        import torch
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
        enc = self.tok.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt",
            return_dict=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        input_len = enc["input_ids"].shape[1]
        gen_kwargs = dict(max_new_tokens=max_new_tokens or self.max_new_tokens,
                          pad_token_id=self.tok.eos_token_id)
        if sample:
            gen_kwargs.update(do_sample=True, temperature=self.temperature,
                              top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.no_grad():
            out = self.model.generate(**enc, **gen_kwargs)
        text = self.tok.decode(out[0][input_len:], skip_special_tokens=True)
        return text.strip().strip('"').strip()

    def generate(self, parent_a: str, parent_b: str) -> str:
        user = (f"PROMPT-PAI 1:\n{parent_a}\n\nPROMPT-PAI 2:\n{parent_b}\n\n"
                "Gere o PROMPT-FILHO.")
        child = self._chat(OPERATOR_SYSTEM_PROMPT, user)
        if "{pergunta}" not in child:
            child += "\n\n{pergunta}"
        return child

    def translate(self, text_en: str) -> str:
        """Traduz EN->PT (usado no preparo do GSM8K), de graça, no mesmo modelo."""
        return self._chat(
            "Traduza o texto a seguir para o português do Brasil, preservando "
            "TODOS os números e nomes. Responda apenas com a tradução, sem comentários.",
            text_en, max_new_tokens=256, sample=False)


class MockOperator(SemanticOperator):
    """Gera um filho sinteticamente combinando trechos dos pais. Offline e grátis.

    Serve para validar o fluxo evolutivo e as métricas sem chamar nenhuma API.
    """
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def generate(self, parent_a: str, parent_b: str) -> str:
        a = parent_a.replace("{pergunta}", "").strip().split()
        b = parent_b.replace("{pergunta}", "").strip().split()
        cut_a = a[: max(1, len(a) // 2)]
        cut_b = b[len(b) // 2:]
        words = cut_a + cut_b
        # "mutação": às vezes encurta (pressão por concisão)
        if self.rng.random() < 0.5 and len(words) > 4:
            words = words[: int(len(words) * 0.8)]
        child = " ".join(words).strip()
        return (child or "Resolva passo a passo.") + "\n\n{pergunta}"


def make_operator(provider: str, **kw) -> SemanticOperator:
    provider = (provider or "mock").lower()
    if provider == "openai":
        return OpenAIOperator(**{k: v for k, v in kw.items()
                                 if k in ("model", "temperature")})
    if provider in ("local", "hf"):
        return LocalHFOperator(**{k: v for k, v in kw.items()
                                  if k in ("model_name", "temperature",
                                           "max_new_tokens")})
    if provider == "mock":
        return MockOperator(**{k: v for k, v in kw.items() if k == "seed"})
    raise ValueError(f"Operador desconhecido: {provider}")
