"""
População inicial: prompts-semente de Chain-of-Thought em português.

Inclui formulações canônicas da literatura (Zero-shot CoT de Kojima et al., 2022;
Few-shot CoT de Wei et al., 2022) e variações manuais. O placeholder {pergunta}
é substituído pelo enunciado do problema no momento da avaliação.
"""

# Zero-shot CoT (variações da instrução "pensar passo a passo")
ZERO_SHOT_SEEDS = [
    "Resolva o seguinte problema de matemática. Vamos pensar passo a passo.\n\n{pergunta}",
    "Leia o problema e raciocine cuidadosamente, etapa por etapa, antes de dar a resposta final.\n\n{pergunta}",
    "Você é um tutor de matemática. Explique seu raciocínio passo a passo e termine com 'Resposta: <número>'.\n\n{pergunta}",
    "Pense com calma e mostre cada passo do cálculo. Ao final, escreva apenas o resultado numérico.\n\n{pergunta}",
    "Decomponha o problema em etapas simples, resolva cada uma e some os resultados no final.\n\n{pergunta}",
]

# Few-shot CoT (um exemplo de demonstração + o problema-alvo)
FEW_SHOT_SEEDS = [
    (
        "Exemplo:\n"
        "P: A Maria tinha 5 maçãs e comprou mais 7. Quantas maçãs ela tem?\n"
        "R: Ela tinha 5 e comprou 7, então 5 + 7 = 12. Resposta: 12\n\n"
        "Agora resolva, mostrando o raciocínio passo a passo:\n{pergunta}"
    ),
    (
        "Siga o exemplo e raciocine passo a passo.\n"
        "P: Um trem percorre 60 km em 2 horas. Qual a velocidade média?\n"
        "R: Velocidade = distância / tempo = 60 / 2 = 30. Resposta: 30\n\n"
        "P: {pergunta}\nR:"
    ),
]


def initial_prompts(strategy: str = "mixed") -> list[str]:
    """Retorna a lista de prompts-semente conforme a estratégia inicial.

    strategy: "zero_shot" | "few_shot" | "mixed"
    """
    if strategy == "zero_shot":
        return list(ZERO_SHOT_SEEDS)
    if strategy == "few_shot":
        return list(FEW_SHOT_SEEDS)
    return list(ZERO_SHOT_SEEDS) + list(FEW_SHOT_SEEDS)
