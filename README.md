# Evolução Semântica Multi-Objetivo para Otimização de Prompts de Cadeia de Pensamento (Chain-of-Thought)

Trabalho de Conclusão de Curso (TCC II) — Bacharelado em Ciência da Computação
**Universidade Federal de Ouro Preto (UFOP)** — Departamento de Computação

- **Autor:** Fábio Tavares Pinto
- **Orientador:** Gladston Juliano Prates Moreira
- **Banca:** Ivan Meneghini · Sara Pinheiro Câmara
- **Defesa:** 11 de dezembro de 2026

---

## Sobre o trabalho

Este trabalho propõe, implementa e avalia o **MOPrompt**, um *framework* de **otimização evolutiva
multi-objetivo** (NSGA-II) que otimiza *prompts* de **Chain-of-Thought (CoT)** equilibrando dois
objetivos conflitantes: **maximizar a acurácia** e **minimizar o custo em *tokens***. Um LLM atua
como operador genético semântico (*crossover* + mutação), e a avaliação ocorre em uma tarefa de
raciocínio matemático em português (GSM8K traduzido).

**Resultado principal:** o MOPrompt obteve um melhor compromisso global custo × acurácia que a
*baseline* mono-objetivo (EvoPrompt), com **hipervolume médio de 0,747 contra 0,689**, oferecendo
um conjunto de soluções de compromisso em vez de uma única instrução.

---

## Estrutura do repositório

| Pasta/arquivo | O que é |
|---|---|
| **`TCC2_Monografia_Fabio.pdf`** | 📄 Versão final da monografia (PDF). |
| **`Monografia_2/`** | Código-fonte LaTeX (abnTeX2 / ABNT). |
| **`experimentos/`** | Código do experimento: *framework* MOPrompt, *baseline* EvoPrompt e notebook do Colab. |
| **`defesa/`** | Material da defesa: slides (`.pptx`) e roteiro de apresentação (`.pdf`). |

### Compilar a monografia
Suba a pasta `Monografia_2/` no [Overleaf](https://www.overleaf.com) (ou use um TeX local) e compile
o arquivo `Monografia.tex`:
```bash
cd Monografia_2 && latexmk -pdf Monografia.tex
```

### Rodar o experimento
Veja as instruções em [`experimentos/README.md`](experimentos/README.md). Em resumo: abra o
`experimentos/rodar_colab.ipynb` no Google Colab (GPU grátis), envie o código e siga os passos —
tudo roda com modelos abertos (Qwen2.5-3B como gerador e Gemma-2B como avaliador), sem custo.

---

## Tecnologias

Python · Hugging Face Transformers · NSGA-II · LaTeX (abnTeX2) · Google Colab
