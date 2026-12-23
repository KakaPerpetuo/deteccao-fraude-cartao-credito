# Detecção de Fraude em Cartão de Crédito

Projeto de classificação em dados reais de transações de cartão de crédito (`creditcard.csv`), desenvolvido no Google Colab com foco em desbalanceamento severo, avaliação orientada à classe de fraude (`Class = 1`) e explicabilidade com SHAP.

## O problema e o impacto do desbalanceamento
A base avaliada conta com **56.962 transações no conjunto de teste**, sendo apenas **98 fraudes** (~0,17%) e **56.864 transações normais** (~99,83%). Em cenários com esse nível de assimetria, a acurácia é enganosa: um modelo ingênuo que classifica tudo como normal atinge ~99,8% de acurácia sem capturar nenhuma fraude. Por isso, a análise prioriza **recall**, **precisão**, **F1-score** na classe `1`, além de **ROC-AUC** e **PR-AUC** (a curva mais informativa para classes raras).

## Preparação dos dados
- Leitura direta da base pela URL oficial do TensorFlow (`creditcard.csv`), sem versionar o arquivo no repositório (por ultrapassar o limite de 100 MB do GitHub).
- Criação de `Amount_log` via `np.log1p(Amount)` para reduzir a assimetria dos valores monetários.
- Divisão estratificada (`stratify`) entre treino e teste para manter a proporção de fraudes em ambos os conjuntos.
- Padronização com `StandardScaler` integrada ao fluxo de modelagem para evitar *data leakage*.

## Comparação entre modelos (classe de fraude = 1, limiar = 0,5)

| Modelo | Precisão | Recall | F1-score | ROC-AUC | PR-AUC | Acurácia geral |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Regressão Logística (`class_weight="balanced"`) | 0.0603 | 0.9184 | 0.1131 | 0.9711 | 0.7113 | 0.9752 |
| Random Forest (`class_weight="balanced"`) | 0.9610 | 0.7551 | 0.8457 | 0.9572 | 0.8590 | 0.9995 |
| **XGBoost (`scale_pos_weight`)** | **0.8632** | **0.8367** | **0.8497** | **0.9679** | **0.8738** | **0.9995** |

- **Leitura executiva:** A **Regressão Logística** obteve o maior recall (0.9184), mas com precisão muito baixa (0.0603), gerando excesso de alertas falsos. O **Random Forest** teve a maior precisão (0.9610), porém perdeu mais fraudes (recall 0.7551). O **XGBoost** apresentou o melhor equilíbrio geral (**F1 = 0.8497** e **PR-AUC = 0.8738**).

## Limiar de decisão e explicabilidade (SHAP)

### Ajuste de limiar (Pipeline com Regressão Logística)
| Limiar | Recall | Precisão | F1-score |
| :---: | :---: | :---: | :---: |
| 0.5 | 0.9184 | 0.0623 | 0.1167 |
| 0.3 | 0.9184 | 0.0268 | 0.0521 |

- **Decisão:** Reduzir o limiar de `0.5` para `0.3` **não aumentou o recall** (permaneceu em `0.9184`), mas reduziu a precisão de `0.0623` para `0.0268` (e o F1 de `0.1167` para `0.0521`). Na prática, para o pipeline testado, `0.3` só adiciona ruído operacional sem ganho de cobertura — evidenciando a necessidade de validar o limiar também em modelos com melhor PR-AUC (como XGBoost ou Random Forest).

### Importância de variáveis e SHAP
- **Importância global (Random Forest):** liderada por `V14` (0.1727), `V4` (0.1154), `V10` (0.1115), `V12` (0.0935) e `V17` (0.0924), seguidas por `V3`, `V11`, `V16` e `Amount_log` (0.0117)[cite: 1].
- **SHAP (beeswarm):** no resumo salvo no notebook, `V4`, `V14`, `V10`, `V12`, `V16`, `V1` e `Time` concentram os maiores impactos sobre a saída do modelo, com caudas extensas em valores extremos (especialmente em `V10`, `V14`, `V4`, `V1` e `V8`)[cite: 2, 3].
- **Observação técnica da execução:** o SHAP emitiu aviso de subamostragem do *background* (`max_samples=100` a partir de 1.000 amostras), o que acelera o cálculo no Colab, mas deve ser considerado ao interpretar estabilidade fina[cite: 1, 2].

## O que mudei em relação ao que a Expert fez
- Uso de `scale_pos_weight` no XGBoost (em vez de assumir `class_weight="balanced"` de forma uniforme).
- Encapsulamento da padronização e do estimador em `Pipeline` com `GridSearchCV` focado em `recall`.
- Registro explícito do *trade-off* ao testar o limiar `0.3`, documentando que ele não superou `0.5` em recall nesse experimento e degradou fortemente a precisão.
- Amostragem controlada na geração do SHAP para viabilizar a execução no Google Colab[cite: 1, 2].

## Como reproduzir
1. Abra o notebook no Google Colab e execute todas as células em sequência (**Runtime -> Run all**).
2. A base é carregada diretamente pela URL do TensorFlow; nenhum arquivo `.csv` é armazenado no repositório.
