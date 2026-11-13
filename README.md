# Hierarchical segmentation of handwritten documents

Reimplementação estruturada do pipeline da dissertação de mestrado em Processamento de Sinais e Imagens (FEI): segmentação hierárquica de documentos manuscritos históricos em **regiões** (U-Net multiclasse), **linhas** (HPP + seam carving) e **palavras**.

> **Status:** em reimplementação. Fase 0 (ambiente e repositório) concluída.

## Estratégia

1. **v0** — porte fiel do notebook original. Critério: reproduzir a Tabela 9 da dissertação dentro da variação entre seeds.
2. **v1** — correção dos problemas identificados no notebook, com a comparação v0 × v1 documentada.

## Dados

O dataset **não é publicado**. A autorização da Diocese cobre apenas as imagens mostradas no artigo. Este repositório não contém imagens, máscaras nem pesos treinados (ver `.gitignore`).

## Estrutura

```
configs/      # um YAML por experimento
src/segdoc/   # pacote Python com a lógica do pipeline
scripts/      # treino, avaliação e agregação de resultados
notebooks/    # bootstrap do Colab, exploração e figuras
tests/
```

## Ambiente

O código roda no Google Colab com GPU (T4), usando as bibliotecas pré-instaladas no runtime.

**Diferença em relação à dissertação:** a Tabela 6 da dissertação registra Python 3.11, TensorFlow 2.18.0, Keras 3.8.0 e NumPy 2.0.2. O Colab passou a usar Python 3.13, para o qual o TensorFlow 2.18 e o NumPy 2.0.2 não estão disponíveis. A reimplementação usa as versões atuais do Colab (na Fase 0: TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.4.6), e cada execução registra as versões usadas junto com os resultados.

### Uso no Colab

Abra `notebooks/00_bootstrap_colab.ipynb` com o kernel conectado a um runtime do Colab com GPU e rode as células. O notebook clona o repositório, instala o pacote em modo editável (`pip install -e .`), verifica a GPU e roda os testes. O repositório é privado, então é preciso um token do GitHub com acesso de leitura.

## Fluxo de desenvolvimento

- Código editado localmente no VS Code e versionado pelo GitHub Desktop; o runtime do Colab só executa (clone a cada sessão).
- Uma branch por fase; merge na `main` depois do checkpoint da fase.
- Notebooks são commitados **sem saídas**.