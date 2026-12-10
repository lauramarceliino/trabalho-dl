# 2. O que falta para concluir a etapa experimental em CPU?

## Status

Para a comparação desta rodada em CPU, as cinco tarefas indispensáveis abaixo
foram realizadas e conferidas. Os três modelos foram treinados com uma seed e
avaliados no mesmo split de teste. Não há outro job de treinamento necessário
para fechar esta rodada; ainda é preciso integrar os resultados e as limitações
ao texto final do trabalho.

## Indispensável

### 1. Consolidar a metodologia

O experimento usa a Global View (`g`), com 2.001 pontos por amostra, e a mesma
divisão por estrela (`kepid`) para os três modelos: 2.350 amostras de treino,
783 de validação e 783 de teste. O split reserva estrelas distintas entre as
partições. A classe positiva é PC (1); AFP/NTP é a classe negativa (0).

Os três treinamentos foram executados em CPU, com 8 threads, seed 42, AdamW,
taxa de aprendizado `0,001`, `weight_decay=0,0001`, `BCEWithLogitsLoss` com
`pos_weight=3,122807` calculado no treino, máximo de 50 épocas e early stopping
com paciência 8 monitorado pelo F1 de validação. O threshold para converter
probabilidades em classes foi `0,5`.

| Modelo | Job de treino | Arquitetura | Batch de treino | Épocas executadas | Melhor checkpoint | Parâmetros |
|---|---:|---|---:|---:|---|---:|
| CNN 1D | 2310441 | Três blocos Conv1D (32/64/128 filtros; kernels 7/5/3), BatchNorm e ReLU; MaxPool nos dois primeiros blocos; Adaptive Average Pooling, dropout 0,3 e camada linear | 64 | 40 | Época 32, pelo F1 de validação | 35.841 |
| Transformer patch16 | 2311880 | Conv1D com kernel/stride 16 projeta a curva em 126 tokens; encoder com `d_model=64`, 4 cabeças, 2 camadas, feed-forward 128, GELU, dropout 0,3 e pooling médio | 32 | 19 | Época 11, pelo F1 de validação | 68.225 |
| Transformer full-resolution | 2312248 | Projeção linear dos 2.001 pontos; encoder com `d_model=64`, 4 cabeças, 2 camadas, feed-forward 128, GELU, dropout 0,3 e pooling médio | 8 | 27 | Época 19, pelo F1 de validação | 67.265 |

O job original do full-resolution, 2310469, foi cancelado pelo limite de tempo
do Slurm. O checkpoint avaliado nesta etapa vem da execução posterior 2312248,
que encerrou pelo early stopping.

As configurações e implementações podem ser consultadas nos scripts de
[treinamento da CNN](./scripts/03_train_cnn_npad.py),
[treinamento do patch16](./scripts/06_train_transformer_npad.py) e
[treinamento full-resolution](./scripts/06_train_transformer_fullres_npad.py),
além dos módulos [CNN1D](../models/cnn1d.py) e
[Transformer](../models/transformer.py).

Os tempos registrados pelos logs de treino foram 193,72 s para a CNN, 262,03 s
para o patch16 e 36.030,15 s para o full-resolution. Esses valores são tempos
de execução observados, não uma comparação controlada de velocidade: a
equivalência dos nós físicos não foi confirmada.

Os logs e scripts Slurm registram os recursos solicitados abaixo. Memória é
alocação pedida ao Slurm, não uma medição de uso; hostname identifica o nó real
somente quando aparece explicitamente no log.

| Job/modelo | Tempo de treino | Partição e alocação solicitada | Hostname registrado |
|---|---:|---|---|
| 2310441 — CNN 1D | 193,72 s | `amd-512`, 1 nó, 1 tarefa, 8 CPUs, 16 GB, limite de 2 h | `r2n20.npad.internal` |
| 2311880 — Transformer patch16 | 262,03 s | `amd-512`, 1 nó, 1 tarefa, 8 CPUs, 32 GB, limite de 8 h | Não registrado no `.out` |
| 2312248 — Transformer full-resolution | 36.030,15 s | `amd-512`, 1 nó, 1 tarefa, 8 CPUs, limite de 2 dias | Não registrado no `.out` |

Os três treinamentos usaram CPU e 8 threads. O nome da partição e a alocação
Slurm não permitem inferir o modelo do processador, frequência, número de
núcleos físicos do nó ou RAM física. O
[`.err` do job full-resolution cancelado 2310469](./resultados/transformer/slurm-2310469.err)
identifica `r2n20` e o cancelamento por limite de tempo; isso não comprova que
a execução concluída 2312248 usou o mesmo nó. Portanto, os tempos históricos
não devem ser tratados como comparação controlada entre hardwares.

### 2. Documentar a avaliação final

O job 2319156 avaliou os três checkpoints no `test_idx`, com 783 amostras: 593
AFP/NTP e 190 PC. A avaliação ocorreu em CPU, com 8 threads, batch 8 e threshold
fixo de `0,5`. Os checkpoints foram escolhidos anteriormente pelo F1 de
validação; o conjunto de teste não foi usado para treinar ou escolher os
checkpoints.

A saída do job informa conclusão da avaliação e lista os artefatos produzidos:
[log Slurm 2319156](./slurm-evaluate-test-3-models-2319156.out). O `.err`
contém somente avisos do PyTorch referentes a `norm_first=True`, sem erro que
tenha impedido a conclusão. Os parâmetros e versões do ambiente estão
registrados em
[evaluation_log.txt](./resultados/avaliacao-teste-3-modelos/evaluation_log.txt).

### 3. Consolidar e conferir os resultados

A avaliação unificada está em
[avaliacao-teste-3-modelos](./resultados/avaliacao-teste-3-modelos/). O
`metrics_test.csv` contém uma linha por modelo e 783 amostras por linha;
`predictions_test.csv` contém 783 índices de teste distintos, os rótulos reais,
as probabilidades, as predições e o threshold.

Foi conferido que aplicar o threshold `0,5` às probabilidades no CSV reproduz
as predições e as contagens da matriz de confusão registradas em
`metrics_test.csv`:

| Modelo | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| CNN 1D | 467 | 126 | 21 | 169 |
| Transformer patch16 | 522 | 71 | 10 | 180 |
| Transformer full-resolution | 540 | 53 | 41 | 149 |

As métricas completas estão em
[metrics_test.csv](./resultados/avaliacao-teste-3-modelos/metrics_test.csv);
as predições por amostra em
[predictions_test.csv](./resultados/avaliacao-teste-3-modelos/predictions_test.csv);
e os tempos, parâmetros e fontes dos logs em
[computational_comparison.csv](./resultados/avaliacao-teste-3-modelos/computational_comparison.csv).
O job também produziu as matrizes de confusão da
[CNN](./resultados/avaliacao-teste-3-modelos/confusion_matrix_cnn.png),
[patch16](./resultados/avaliacao-teste-3-modelos/confusion_matrix_transformer.png)
e [full-resolution](./resultados/avaliacao-teste-3-modelos/confusion_matrix_transformer_fullres.png),
o [gráfico comparativo de métricas](./resultados/avaliacao-teste-3-modelos/metrics_comparison.png),
a [curva ROC](./resultados/avaliacao-teste-3-modelos/roc_curve_comparison.png) e
a [curva Precision-Recall](./resultados/avaliacao-teste-3-modelos/precision_recall_comparison.png)
na mesma pasta.

| Métrica no teste | CNN 1D | Transformer patch16 | Transformer full-resolution |
|---|---:|---:|---:|
| Acurácia | 0,8123 | 0,8966 | 0,8799 |
| Precisão | 0,5729 | 0,7171 | 0,7376 |
| Recall | 0,8895 | 0,9474 | 0,7842 |
| F1-score | 0,6969 | 0,8163 | 0,7602 |
| ROC-AUC | 0,9243 | 0,9472 | 0,9426 |
| Average precision | 0,7519 | 0,7823 | 0,7773 |

Com threshold `0,5`, o patch16 obteve os maiores valores de acurácia, recall,
F1, ROC-AUC e average precision neste split. O full-resolution obteve a maior
precisão e menos falsos positivos (53), mas também mais falsos negativos (41)
que o patch16 (10). A interpretação deve considerar o custo relativo de falsos
positivos e falsos negativos na aplicação.

#### Protocolo da medição de inferência

Os três modelos estavam em modo de avaliação (`eval`) e a inferência foi
executada sob `torch.inference_mode()`. Antes da cronometragem, cada modelo
recebeu um batch de aquecimento de 8 amostras; esse batch não faz parte dos
tempos. Em seguida, o script cronometrava cinco passagens completas pelas 783
amostras, com batch 8, alternando a ordem dos modelos entre repetições.

O cronômetro envolvia a passagem completa por batches, incluindo fatiamento,
forward, sigmoid e conversão/concatenação das probabilidades em NumPy. Os dados
foram carregados e transformados em tensor antes do cronômetro. Como modelo e
dados estavam em CPU, não houve transferência CPU-GPU; a preparação de `X_test`
também ficou fora do tempo de inferência. A criação dos modelos e o
carregamento/aplicação dos checkpoints ficaram fora dessa medição; o tempo de
carregamento é registrado separadamente em
`checkpoint_setup_load_seconds`. Para as métricas, foram usadas as
probabilidades da última passagem; as cinco repetições serviram para calcular
os tempos, não para fazer ensemble.

| Modelo | Média por passagem completa (desvio padrão amostral) | Média por amostra | Carregamento/aplicação do checkpoint |
|---|---:|---:|---:|
| CNN 1D | 0,2150 s (0,0134 s) | 0,275 ms | 0,0329 s |
| Transformer patch16 | 0,2321 s (0,0100 s) | 0,296 ms | 0,0070 s |
| Transformer full-resolution | 38,7980 s (0,5644 s) | 49,550 ms | 0,0075 s |

Esses valores são medidos na mesma execução, CPU, 8 threads, batch e conjunto
de teste. A RAM não foi medida.

### 4. Explicar a seleção dos checkpoints

Em todos os casos, o checkpoint foi selecionado pelo maior F1 no conjunto de
validação, e não pelo resultado no teste:

| Modelo | Época selecionada pelo F1 de validação | Melhor F1 de validação | Maior ROC-AUC de validação |
|---|---:|---:|---|
| CNN 1D | 32 | 0,7025 | 0,9217, época 33 |
| Transformer patch16 | 11 | 0,8046 | 0,9419, época 15 |
| Transformer full-resolution | 19 | 0,7753 | 0,9398, época 18 |

No full-resolution, portanto, o checkpoint utilizado no teste foi o da época
19, embora a maior ROC-AUC de validação tenha ocorrido na época 18. Essa
distinção evita sugerir que o modelo foi escolhido com base na métrica de teste
ou na ROC-AUC.

### 5. Registrar as limitações

- **Uma seed e uma divisão:** os resultados descrevem os checkpoints neste
  split; não quantificam a variação entre seeds ou divisões, nem demonstram
  superioridade geral.
- **Batches de treino diferentes:** CNN 64, patch16 32 e full-resolution 8.
  Essa diferença afeta a dinâmica de otimização e deve ser considerada ao
  atribuir diferenças exclusivamente à arquitetura.
- **Tempos de treinamento:** todos os logs registram CPU e 8 threads, mas a
  equivalência dos nós físicos não foi confirmada. Os tempos de treino são
  descritivos, não uma comparação controlada de desempenho computacional.
- **Memória:** não há medição isolada confiável de RAM para cada modelo.
- **Acesso repetido ao teste:** o job 2312199 já havia avaliado CNN e patch16;
  o job 2319156 repetiu a avaliação desses modelos e acrescentou o
  full-resolution. Não há registro de ajuste de threshold ou seleção de
  checkpoint com base nesses resultados, mas a repetição do acesso deve ser
  mencionada. Para a tabela conjunta, use os artefatos do job 2319156.
- **Threshold:** os resultados de classificação dependem do threshold fixo
  `0,5`. Ele não foi otimizado usando o conjunto de teste.

### Conclusão da etapa

Para a rodada experimental atual em CPU, treinamento, seleção por validação,
avaliação dos três modelos no teste e conferência dos artefatos estão
concluídos. O passo restante é integrar esta metodologia, a tabela de
resultados e as limitações ao relatório final. Treinar várias seeds ou avaliar
em uma nova divisão é recomendável para conclusões mais gerais, mas constitui
uma extensão do experimento atual, não uma condição para relatar esta rodada.

### Complementos recomendáveis

As curvas ROC e Precision-Recall dos três modelos já foram geradas em
[roc_curve_comparison.png](./resultados/avaliacao-teste-3-modelos/roc_curve_comparison.png)
e
[precision_recall_comparison.png](./resultados/avaliacao-teste-3-modelos/precision_recall_comparison.png).
O
[gráfico comparativo de métricas](./resultados/avaliacao-teste-3-modelos/metrics_comparison.png)
já inclui precisão, recall e F1, além das demais métricas. As matrizes de
confusão individuais e as curvas de aprendizado separadas continuam
disponíveis; a execução complementar também gerou as comparações lado a lado:
[matrizes de confusão dos três modelos](./resultados/avaliacao-teste-3-modelos/analise_complementar/confusion_matrices_3_models.png)
e [curvas de treino e validação](./resultados/avaliacao-teste-3-modelos/analise_complementar/learning_curves_3_models.png).

O script
[09_postprocess_evaluation.py](./scripts/09_postprocess_evaluation.py) usa os
CSVs e históricos já salvos, sem carregar checkpoints nem repetir inferência.
Ele já foi executado no NPAD e gerou também o
[resumo dos padrões de erro](./resultados/avaliacao-teste-3-modelos/analise_complementar/error_pattern_summary.csv)
e os [casos de erro por amostra](./resultados/avaliacao-teste-3-modelos/analise_complementar/shared_exclusive_error_cases.csv).
Para reproduzir as saídas, a partir da raiz do projeto execute:

```bash
module load softwares/python/3.10.5-gnu8
source .venv/bin/activate
python execucao-npad/scripts/09_postprocess_evaluation.py
```

Os CSVs contêm oito padrões de erro somando as 783 amostras e 216 casos com
erro em pelo menos um modelo.

A análise das predições salvas identifica estes padrões no teste:

| Padrão de erro por amostra | Amostras | AFP/NTP (0) | PC (1) |
|---|---:|---:|---:|
| Nenhum modelo errou | 567 | 426 | 141 |
| Somente CNN | 86 | 82 | 4 |
| Somente patch16 | 23 | 20 | 3 |
| Somente full-resolution | 29 | 7 | 22 |
| CNN e patch16 | 13 | 12 | 1 |
| CNN e full-resolution | 20 | 7 | 13 |
| patch16 e full-resolution | 17 | 14 | 3 |
| Os três modelos | 28 | 25 | 3 |

O padrão representa o conjunto exato de modelos que erraram cada amostra.
Assim, 567 amostras foram classificadas corretamente por todos e 28 foram
erradas pelos três; no grupo compartilhado, os 25 casos AFP/NTP são falsos
positivos comuns e os 3 casos PC são falsos negativos comuns. No total, houve
147 erros da CNN (126 FP, 21 FN), 81 do patch16 (71 FP, 10 FN) e 94 do
full-resolution (53 FP, 41 FN). A análise é por amostra (`dataset_index`),
não por estrela única: diferentes amostras podem ter o mesmo `kepid`.
Trata-se de uma descrição retrospectiva do teste; esses padrões não devem ser
usados para ajustar threshold, arquitetura ou checkpoint.
