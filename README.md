# Triagem de TCEs do Kepler DR24 com Deep Learning

## 1. Introdução e objetivo

O Kepler observou o brilho de estrelas ao longo do tempo. Quedas periódicas
nessa curva de luz podem gerar *Threshold Crossing Events* (TCEs), sinais que
precisam ser triados para distinguir candidatos planetários de fenômenos
astrofísicos que não correspondem a trânsitos planetários. Essa classificação
apoia a priorização de candidatos; não confirma a existência de um planeta.

Este projeto compara três modelos de Deep Learning para classificar TCEs do
catálogo Kepler DR24: uma CNN 1D, um Transformer Encoder Patch16 e um
Transformer Encoder full-resolution. Os modelos recebem a Global View das
curvas de luz e foram treinados e avaliados em CPU e GPU.

**Pergunta do estudo:** como essas arquiteturas se comparam na classificação
dos TCEs deste dataset e qual custo computacional foi observado nas execuções
disponíveis?

O objetivo é avaliar qualidade preditiva e custo de execução nas condições
experimentais documentadas. Os resultados não demonstram superioridade
universal de uma arquitetura ou plataforma e não constituem validação
astronômica independente.

## 2. Fundamentação e justificativa

Uma CNN 1D aplica filtros locais ao longo da série temporal e compartilha os
pesos desses filtros entre posições. Isso oferece uma referência adequada para
detectar padrões locais em sinais sequenciais; redes convolucionais também já
foram estudadas na identificação de sinais planetários do Kepler [2] e na
classificação de séries temporais [3].

Transformers usam mecanismos de atenção para combinar informações entre
posições da sequência [4]. Como a atenção considera a ordem dos pontos por meio
de codificação posicional, é pertinente investigar se ela ajuda a representar
padrões temporais na curva de luz. Trabalhos sobre Transformers para séries
temporais fornecem contexto metodológico, mas não substituem a avaliação neste
dataset [5].

Esta comparação é experimental, não uma afirmação prévia de que Transformers
sejam melhores: a CNN é a baseline convolucional; Patch16 testa uma sequência
reduzida por blocos; e full-resolution testa a sequência sem agrupamento. A
literatura sobre o catálogo Kepler DR24 e TCEs é descrita por Coughlin et al.
[1].

## 3. Dataset e preparação

O dataset parte dos TCEs rotulados no catálogo Kepler DR24 do
[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/), usando as
classes históricas do treinamento do *Autovetter*: **Planetary Candidate
(PC)** e **Astrophysical False Positive / Non-Transiting Phenomena
(AFP/NTP)**. PC significa candidato planetário, não planeta confirmado.

O dataset processado contém **3.916 amostras de 2.434 estrelas**: 950 PC
(24,26%) e 2.966 AFP/NTP (75,74%).

Cada TCE possui uma Global View (`g`) de 2.001 pontos e uma Local View (`l`) de
201 pontos. A preparação dobra e normaliza curvas de luz, calcula medianas em
bins e descarta curvas com menos da metade dos bins preenchidos. **Os três
modelos deste estudo usam somente a Global View**; a Local View está no arquivo,
mas não foi usada como entrada.

O pré-processamento implementado em [`01_build_dataset.py`](./scripts/01_build_dataset.py)
segue estas etapas:

1. Consulta os rótulos PC, AFP e NTP e remove registros sem os campos
   necessários ou sem período/duração positivos.
2. Baixa curvas Kepler de cadência longa, une as observações disponíveis,
   remove valores ausentes e outliers e achata a tendência, mascarando os
   trânsitos.
3. Dobra a curva pelo período orbital. A Global View cobre uma fase de
   `-período/2` a `+período/2`; a Local View cobre `-2 × duração` a
   `+2 × duração`.
4. Calcula a mediana em cada bin (2.001 bins globais e 201 locais). Descarta a
   representação se menos de 50% dos bins tiverem dados e interpola bins
   vazios nos demais casos.
5. Centraliza cada representação pela mediana e normaliza pela magnitude do
   menor valor. As representações são armazenadas em `float32`; os rótulos são
   `1` para PC e `0` para AFP/NTP.

| Array | Dimensão | Tipo | Uso neste estudo |
|---|---:|---|---|
| `g` | `(3916, 2001)` | `float32` | Entrada dos três modelos |
| `l` | `(3916, 201)` | `float32` | Não utilizada |
| `y` | `(3916,)` | `int64` | Rótulo binário |
| `kepid` | `(3916,)` | `int64` | Identificador da estrela e grupo |
| `period` | `(3916,)` | `float32` | Metadado |
| `duration` | `(3916,)` | `float32` | Metadado |

Antes da divisão, [`02_prepare_data.py`](./scripts/02_prepare_data.py) verifica
dimensões consistentes, valores finitos e rótulos binários. O arquivo
verificado é [`dataset.npz`](./data/data_dr24/dataset.npz).

## 4. Metodologia e divisão dos dados

A divisão foi criada em duas etapas com `StratifiedGroupKFold`, usando
`kepid` como grupo e `random_state=42`: primeiro, 80% para desenvolvimento e
20% para teste; em seguida, os dados de desenvolvimento foram separados em
75% para treino e 25% para validação. A estratificação busca manter a
proporção entre as classes, enquanto o agrupamento impede que TCEs da mesma
estrela apareçam em treino, validação e teste.

| Conjunto | Amostras | PC | AFP/NTP | Estrelas |
|---|---:|---:|---:|---:|
| Treinamento | 2.350 | 570 | 1.780 | 1.465 |
| Validação | 783 | 190 | 593 | 482 |
| Teste | 783 | 190 | 593 | 487 |
| **Total** | **3.916** | **950** | **2.966** | **2.434** |

As contagens foram conferidas no dataset e em [`splits.npz`](./data/splits/splits.npz);
o procedimento está em [`02_prepare_data.py`](./scripts/02_prepare_data.py).
Os checkpoints são selecionados pelo F1 de validação, não pelo conjunto de
teste.

**Ressalva sobre o teste:** o split foi separado do treinamento, mas não
permaneceu inédito durante todo o projeto. O job 2312199 avaliou CNN e Patch16,
o job 2319156 avaliou os três modelos em CPU e o job 2329909 voltou a avaliar
os três checkpoints em GPU no mesmo split. Os resultados de teste devem,
portanto, ser apresentados como avaliações repetidas do mesmo conjunto, não
como validação independente nem como teste nunca consultado.

## 5. Arquiteturas

### CNN 1D

A CNN recebe tensores no formato `(batch, 1, 2001)`. Sua parte convolucional
tem três camadas Conv1D com 32, 64 e 128 filtros e kernels 7, 5 e 3,
respectivamente; cada camada é seguida por BatchNorm e ReLU. Há MaxPooling
após as duas primeiras convoluções, Adaptive Average Pooling, Dropout 0,3 e
uma camada linear que produz um logit. O modelo tem **35.841 parâmetros
treináveis**.

### Transformer Encoder Patch16

Uma Conv1D com kernel e stride 16 projeta blocos temporais em tokens. A entrada
de 2.001 pontos recebe padding à direita até 2.016 pontos e é convertida em
**126 tokens**. O modelo adiciona codificação posicional sinusoidal e aplica
um Transformer Encoder com `d_model=64`, 4 cabeças, 2 camadas, feed-forward de
128 dimensões, ativação GELU e dropout 0,3. A saída é resumida por média
global e encaminhada ao classificador. O modelo tem **68.225 parâmetros
treináveis**.

### Transformer Encoder full-resolution

Esta variante projeta cada ponto de entrada individualmente de 1 para 64
dimensões, adiciona codificação posicional sinusoidal e mantém a sequência
completa de **2.001 tokens** no Encoder. Usa `d_model=64`, 4 cabeças, 2 camadas,
feed-forward de 128 dimensões, GELU e dropout 0,3. A saída é resumida por
média global antes do classificador. Tem **67.265 parâmetros treináveis**.
Diferentemente do Patch16, não agrupa os pontos em patches.

| Variante | Representação temporal | Tokens processados | Parâmetros |
|---|---|---:|---:|
| CNN 1D | Convoluções e pooling | Não se aplica | 35.841 |
| Transformer Patch16 | Blocos de 16 pontos | 126 | 68.225 |
| Transformer full-resolution | Um token por ponto | 2.001 | 67.265 |

Como a matriz de atenção cresce quadraticamente com o número de tokens, o
full-resolution tem cerca de 252 vezes mais elementos de atenção por
cabeça/camada (`2001²` contra `126²`). Essa conta descreve somente a dimensão
da matriz de atenção; **não equivale a uma previsão de speedup total**.
As implementações estão em [`cnn1d.py`](./models/cnn1d.py) e
[`transformer.py`](./models/transformer.py).

## 6. Configuração experimental

As configurações mantidas entre os treinos CPU e GPU foram:

| Configuração | CNN 1D | Patch16 | Full-resolution |
|---|---:|---:|---:|
| Batch de treino | 64 | 32 | 8 |
| Épocas máximas | 50 | 50 | 50 |
| Otimizador | AdamW | AdamW | AdamW |
| Taxa de aprendizado | 0,001 | 0,001 | 0,001 |
| `weight_decay` | 0,0001 | 0,0001 | 0,0001 |
| Função de perda | BCEWithLogitsLoss | BCEWithLogitsLoss | BCEWithLogitsLoss |
| `pos_weight` | 3,1228 | 3,1228 | 3,1228 |
| Early stopping | Paciência 8, pelo F1 de validação | Paciência 8, pelo F1 de validação | Paciência 8, pelo F1 de validação |
| Seed | 42 | 42 | 42 |
| Threshold de avaliação | 0,5 | 0,5 | 0,5 |

O peso positivo é calculado somente com os rótulos do treino. Os checkpoints
reportados abaixo são os de melhor F1 na validação. Não foi usado mixed
precision. O threshold foi mantido em 0,5 na avaliação de teste.

### Ambiente computacional registrado

| Plataforma | Ambiente confirmado nos artefatos |
|---|---|
| CPU | Os três logs registram execução em `cpu`, PyTorch `2.14.1+cu130` e 8 threads. O log da CNN registra Python 3.10.5 e nó `r2n20.npad.internal`; os modelos Transformer não registram o modelo físico do processador. |
| GPU | NVIDIA A100-SXM4-80GB, PyTorch `2.14.1+cu126`, build CUDA 12.6 e Python 3.10.5. A versão de Python foi conferida em `.venv-gpu/pyvenv.cfg`; os logs confirmam que os jobs usaram esse ambiente. |

O sufixo `+cu130` identifica o build CUDA do PyTorch instalado no ambiente
CPU; os logs confirmam que esses jobs executaram no dispositivo `cpu`.

### Métricas de avaliação

PC é a classe positiva. A acurácia mede a proporção total de previsões
corretas; precisão mede a proporção das previsões PC que são PC; recall mede
a proporção dos PC reais recuperados; e F1 é a média harmônica entre precisão
e recall. ROC-AUC avalia a ordenação dos escores ao variar o limiar, enquanto
Average Precision resume a curva precisão-recall. As matrizes de confusão
seguem a ordem TN / FP / FN / TP e usam threshold 0,5.

## 7. Resultados em CPU

### Seleção na validação e duração do treino

| Modelo | Job CPU | Épocas executadas | Época selecionada | Acurácia val. | Precisão val. | Recall val. | F1 val. | ROC-AUC val. | Maior ROC-AUC val. | Tempo de treino |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN 1D | 2310441 | 40 | 32 | 0,8161 | 0,5782 | 0,8947 | 0,7025 | 0,9181 | 0,9217 (ép. 33) | 193,72 s |
| Patch16 | 2311880 | 19 | 11 | 0,8914 | 0,7143 | 0,9211 | 0,8046 | 0,9385 | 0,9419 (ép. 15) | 262,03 s |
| Full-resolution | 2312248 | 27 | 19 | 0,8838 | 0,7302 | 0,8263 | 0,7753 | 0,9375 | 0,9398 (ép. 18) | 36.030,15 s |

Os três jobs usaram CPU e oito threads. O job full-resolution encerrou por
early stopping após 27 épocas; dois dias eram o limite alocado, não a duração
efetiva. O job anterior 2310469 foi cancelado pelo limite de tempo do Slurm.

### Avaliação no teste — job 2319156

O job 2319156 avaliou os três checkpoints no mesmo split de 783 amostras
(593 AFP/NTP e 190 PC), em CPU, batch 8 e threshold 0,5. Os checkpoints
correspondem às melhores épocas de validação indicadas acima.

| Métrica de teste | CNN 1D | Patch16 | Full-resolution |
|---|---:|---:|---:|
| Acurácia | 0,8123 | **0,8966** | 0,8799 |
| Precisão | 0,5729 | 0,7171 | **0,7376** |
| Recall | 0,8895 | **0,9474** | 0,7842 |
| F1-score | 0,6969 | **0,8163** | 0,7602 |
| ROC-AUC | 0,9243 | **0,9472** | 0,9426 |
| Average Precision | 0,7519 | **0,7823** | 0,7773 |
| TN / FP / FN / TP | 467 / 126 / 21 / 169 | 522 / 71 / 10 / 180 | 540 / 53 / 41 / 149 |

Neste split, o Patch16 obteve maior F1, recall e ROC-AUC; o full-resolution
obteve maior precisão e menos falsos positivos. Isso descreve os checkpoints
avaliados e não demonstra superioridade geral.

Artefatos da avaliação CPU:

- [Métricas](./execucao-npad/resultados/avaliacao-teste-3-modelos/metrics_test.csv),
  [predições por amostra](./execucao-npad/resultados/avaliacao-teste-3-modelos/predictions_test.csv)
  e [comparação computacional](./execucao-npad/resultados/avaliacao-teste-3-modelos/computational_comparison.csv).
- [Curva ROC](./execucao-npad/resultados/avaliacao-teste-3-modelos/roc_curve_comparison.png),
  [Precision-Recall](./execucao-npad/resultados/avaliacao-teste-3-modelos/precision_recall_comparison.png)
  e [comparação das métricas](./execucao-npad/resultados/avaliacao-teste-3-modelos/metrics_comparison.png).
- [Matrizes de confusão lado a lado](./execucao-npad/resultados/avaliacao-teste-3-modelos/analise_complementar/confusion_matrices_3_models.png),
  [curvas de aprendizado](./execucao-npad/resultados/avaliacao-teste-3-modelos/analise_complementar/learning_curves_3_models.png)
  e [resumo de erros compartilhados/exclusivos](./execucao-npad/resultados/avaliacao-teste-3-modelos/analise_complementar/error_pattern_summary.csv).

![Comparação das métricas dos modelos na avaliação CPU](./execucao-npad/resultados/avaliacao-teste-3-modelos/metrics_comparison.png)

![Matrizes de confusão dos três modelos em CPU](./execucao-npad/resultados/avaliacao-teste-3-modelos/analise_complementar/confusion_matrices_3_models.png)

## 8. Resultados em GPU

Os treinos e a avaliação GPU usaram PyTorch `2.14.1+cu126` e uma NVIDIA
A100-SXM4-80GB em `gpunode2.npad.internal`. A GPU foi exigida pelos wrappers
para evitar que um job solicitado como GPU executasse silenciosamente em CPU.

### Treinos e checkpoints selecionados

| Modelo | Job GPU | Épocas executadas | Época selecionada | Acurácia val. | Precisão val. | Recall val. | F1 val. | ROC-AUC val. | Tempo de treino |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN 1D | 2329761 | 21 | 13 | 0,8033 | 0,5604 | 0,8789 | 0,6844 | 0,9007 | 8,97 s |
| Patch16 | 2329765 | 15 | 7 | 0,8991 | 0,7160 | 0,9684 | 0,8233 | 0,9447 | 8,98 s |
| Full-resolution | 2329872 | 15 | 7 | 0,8659 | 0,6680 | 0,8895 | 0,7630 | 0,9265 | 78,42 s |

### Avaliação no teste — job 2329909

A avaliação usou 783 exemplos, threshold 0,5 e os checkpoints escolhidos pela
validação. Inferência: batch 8, uma passagem de aquecimento e cinco repetições.

| Métrica de teste | CNN 1D | Patch16 | Full-resolution |
|---|---:|---:|---:|
| Acurácia | 0,8008 | **0,8876** | 0,8697 |
| Precisão | 0,5578 | **0,7008** | 0,6864 |
| Recall | 0,8632 | **0,9368** | 0,8526 |
| F1-score | 0,6777 | **0,8018** | 0,7606 |
| ROC-AUC | 0,9126 | **0,9475** | 0,9324 |
| Average Precision | 0,7377 | **0,7565** | 0,7545 |
| TN / FP / FN / TP | 463 / 130 / 26 / 164 | 517 / 76 / 12 / 178 | 519 / 74 / 28 / 162 |

O Patch16 teve os maiores F1, precisão, recall, ROC-AUC e Average Precision
nesta avaliação GPU. As três matrizes individuais, os CSVs e os gráficos estão em
[`evaluation_test/`](./execucao-npad/resultados/gpu_runs/etapa2-01/evaluation_test/):
[métricas](./execucao-npad/resultados/gpu_runs/etapa2-01/evaluation_test/metrics_test.csv),
[predições](./execucao-npad/resultados/gpu_runs/etapa2-01/evaluation_test/predictions_test.csv),
[comparação computacional](./execucao-npad/resultados/gpu_runs/etapa2-01/evaluation_test/computational_comparison.csv),
[matriz CNN](./execucao-npad/resultados/gpu_runs/etapa2-01/evaluation_test/confusion_matrix_cnn.png),
[matriz Patch16](./execucao-npad/resultados/gpu_runs/etapa2-01/evaluation_test/confusion_matrix_transformer.png),
[matriz full-resolution](./execucao-npad/resultados/gpu_runs/etapa2-01/evaluation_test/confusion_matrix_transformer_fullres.png),
[curva ROC](./execucao-npad/resultados/gpu_runs/etapa2-01/evaluation_test/roc_curve_comparison.png),
[Precision-Recall](./execucao-npad/resultados/gpu_runs/etapa2-01/evaluation_test/precision_recall_comparison.png)
e [comparação das métricas](./execucao-npad/resultados/gpu_runs/etapa2-01/evaluation_test/metrics_comparison.png).

![Comparação de métricas dos modelos na avaliação GPU](./execucao-npad/resultados/gpu_runs/etapa2-01/evaluation_test/metrics_comparison.png)

## 9. Comparação CPU × GPU

As métricas preditivas podem ser colocadas lado a lado porque os modelos foram
avaliados no mesmo split e com threshold 0,5. Isso não isola o efeito do
hardware: são pesos treinados separadamente, uma execução por configuração e
resultados sujeitos à seed, à ordem numérica e às condições de cada execução.

| Modelo | F1 CPU | F1 GPU | ROC-AUC CPU | ROC-AUC GPU | Average Precision CPU | Average Precision GPU |
|---|---:|---:|---:|---:|---:|---:|
| CNN 1D | 0,6969 | 0,6777 | 0,9243 | 0,9126 | 0,7519 | 0,7377 |
| Patch16 | **0,8163** | **0,8018** | 0,9472 | **0,9475** | **0,7823** | 0,7565 |
| Full-resolution | 0,7602 | 0,7606 | 0,9426 | 0,9324 | 0,7773 | 0,7545 |

As pequenas diferenças de F1 não demonstram vantagem de CPU ou GPU. O Patch16
teve o melhor F1 nas duas avaliações; o full-resolution ficou praticamente
igual entre plataformas em F1.

### Tempos observados

| Modelo | Treino CPU | Treino GPU | Inferência CPU por passagem | Inferência GPU por passagem |
|---|---:|---:|---:|---:|
| CNN 1D | 193,72 s | 8,97 s | 0,2150 s | 0,0631 s |
| Patch16 | 262,03 s | 8,98 s | 0,2321 s | 0,0833 s |
| Full-resolution | 36.030,15 s | 78,42 s | 38,7980 s | 0,3739 s |

Os tempos são os reportados pelos logs e pelo
[`computational_comparison.csv` CPU](./execucao-npad/resultados/avaliacao-teste-3-modelos/computational_comparison.csv)
e [GPU](./execucao-npad/resultados/gpu_runs/etapa2-01/evaluation_test/computational_comparison.csv).
As inferências usam cinco passagens, um warm-up e batch 8. No benchmark GPU, a
entrada foi colocada na GPU antes da cronometragem; a cópia das probabilidades
para CPU está incluída. No CPU não há transferência entre dispositivos.

Esses valores são medições das execuções disponíveis, não um speedup rigoroso:
os jobs CPU e GPU usaram nós e recursos diferentes, e o hostname físico dos
treinos CPU Patch16/full-resolution não foi registrado. A RAM não foi medida
de forma confiável.

## 10. Discussão

- **Melhor F1:** o Transformer Patch16 apresentou o maior F1 de teste tanto na
  execução CPU (0,8163) quanto na GPU (0,8018).
- **Precisão:** full-resolution teve a maior precisão em CPU (0,7376); Patch16
  teve a maior na GPU (0,7008).
- **Recall:** Patch16 teve o maior recall nas duas avaliações (0,9474 CPU;
  0,9368 GPU).
- **Patch16 versus full-resolution:** Patch16 reduz a sequência de 2.001 para
  126 tokens, diminuindo a dimensão da atenção quadrática. Nos resultados deste
  split, obteve F1 maior que full-resolution. Isso é compatível com a hipótese
  de que a representação em patches preserva informação útil com menor custo
  de atenção, mas o estudo não isolou causalmente o efeito do patching e não
  permite afirmar que essa seja a razão do resultado.
- **Equilíbrio entre precisão e recall:** Patch16 priorizou recall elevado nas
  duas plataformas. Em CPU, full-resolution teve precisão maior, mas recall
  menor; a CNN também apresentou precisão mais baixa, reduzindo seu F1 apesar
  de recall relativamente alto.
- **Custo observado:** no CPU, Patch16 treinou em 262,03 s e inferiu em
  0,2321 s por passagem; full-resolution levou 36.030,15 s e 38,7980 s. Na
  GPU, os tempos foram 8,98 s e 0,0833 s para Patch16, contra 78,42 s e
  0,3739 s para full-resolution. São medições das execuções disponíveis, não
  estimativas universais.
- **Inferência:** o full-resolution foi o mais demorado nas duas medições
  disponíveis. Os tempos dependem das condições de hardware e protocolo já
  descritas.
- **CPU versus GPU:** diferenças nas métricas são pequenas e não devem ser
  atribuídas causalmente à plataforma. Treinos distintos e uma única execução
  por configuração não permitem essa conclusão.

Os rótulos PC são candidatos definidos pelo catálogo histórico; não significam
que cada objeto tenha sido confirmado como planeta. O sistema é estudado como
triagem de TCEs, não como confirmação astronômica.

## 11. Conclusão

O estudo comparou uma CNN 1D, um Transformer Patch16 e um Transformer
full-resolution na triagem de TCEs do Kepler DR24, usando a Global View e uma
divisão agrupada por estrela. O Patch16 apresentou o melhor F1 de teste nas
avaliações relatadas: 0,8163 em CPU e 0,8018 em GPU. A redução para 126 tokens
também esteve associada a tempos observados muito menores que os do
full-resolution, embora maiores que os da CNN em algumas medições.

Os resultados justificam investigar Transformers neste problema, sobretudo a
variante Patch16, mas a evidência está limitada às arquiteturas, configurações,
split e execuções descritas. Não prova superioridade universal de Transformers
nem confirma que candidatos PC sejam exoplanetas.

## 12. Limitações e próximos passos

- Foi usada uma única seed (42) e uma única divisão dos dados.
- O mesmo conjunto de teste foi avaliado em CPU e GPU e já havia sido usado na
  avaliação CPU antes da etapa GPU. Os resultados GPU são uma extensão
  experimental, não validação independente em novos dados. Não houve seleção
  de checkpoints nem ajuste de hiperparâmetros com base no teste.
- Não houve validação externa em outra missão, como TESS.
- Não existe medição confiável de RAM nos artefatos consultados.
- Os nós CPU e GPU não são equivalentes; o modelo físico da CPU não foi
  registrado em todos os logs. Portanto, os tempos não sustentam uma
  comparação rigorosa de speedup entre plataformas.
- PC é uma classe de candidatos do catálogo, não confirmação definitiva de
  exoplaneta.

Como continuidade, recomenda-se avaliar múltiplas seeds e divisões agrupadas,
manter um teste final sem reutilização durante o desenvolvimento, validar em
dados externos e registrar memória e condições de hardware de forma
padronizada. Esses são próximos passos, não experimentos realizados neste
trabalho.

## 13. Reprodutibilidade e organização

### Scripts e resultados principais

| Finalidade | Arquivos/diretórios |
|---|---|
| Construção do dataset e split | [`01_build_dataset.py`](./scripts/01_build_dataset.py), [`02_prepare_data.py`](./scripts/02_prepare_data.py), `data/data_dr24/dataset.npz`, `data/splits/splits.npz` |
| Arquiteturas | [`models/cnn1d.py`](./models/cnn1d.py), [`models/transformer.py`](./models/transformer.py) |
| Treinos NPAD CPU | [`03_train_cnn_npad.py`](./execucao-npad/scripts/03_train_cnn_npad.py), [`06_train_transformer_npad.py`](./execucao-npad/scripts/06_train_transformer_npad.py), [`06_train_transformer_fullres_npad.py`](./execucao-npad/scripts/06_train_transformer_fullres_npad.py) |
| Avaliação CPU/GPU | [`07_evaluate_test.py`](./execucao-npad/scripts/07_evaluate_test.py), [`09_postprocess_evaluation.py`](./execucao-npad/scripts/09_postprocess_evaluation.py) |
| Resultados CPU | [CNN](./execucao-npad/resultados/cnn1d/), [Patch16](./execucao-npad/resultados/transformer_patch16/), [full-resolution](./execucao-npad/resultados/transformer_fullres_2dias/) e [avaliação](./execucao-npad/resultados/avaliacao-teste-3-modelos/) |
| Resultados GPU | [`gpu_runs/etapa2-01/`](./execucao-npad/resultados/gpu_runs/etapa2-01/) |
| Relatório metodológico CPU | [`etapa_experimental_cpu.md`](./execucao-npad/etapa_experimental_cpu.md) |

### Checkpoints e históricos

| Modelo | Checkpoint CPU | Histórico CPU | Checkpoint GPU | Histórico GPU |
|---|---|---|---|---|
| CNN 1D | [`best_model.pth`](./execucao-npad/resultados/cnn1d/best_model.pth) | [`history.csv`](./execucao-npad/resultados/cnn1d/history.csv) | [`best_model.pth`](./execucao-npad/resultados/gpu_runs/etapa2-01/cnn1d/best_model.pth) | [`history.csv`](./execucao-npad/resultados/gpu_runs/etapa2-01/cnn1d/history.csv) |
| Patch16 | [`best_model.pth`](./execucao-npad/resultados/transformer_patch16/best_model.pth) | [`history.csv`](./execucao-npad/resultados/transformer_patch16/history.csv) | [`best_model.pth`](./execucao-npad/resultados/gpu_runs/etapa2-01/transformer_patch16/best_model.pth) | [`history.csv`](./execucao-npad/resultados/gpu_runs/etapa2-01/transformer_patch16/history.csv) |
| Full-resolution | [`best_model.pth`](./execucao-npad/resultados/transformer_fullres_2dias/best_model.pth) | [`history.csv`](./execucao-npad/resultados/transformer_fullres_2dias/history.csv) | [`best_model.pth`](./execucao-npad/resultados/gpu_runs/etapa2-01/transformer_fullres/best_model.pth) | [`history.csv`](./execucao-npad/resultados/gpu_runs/etapa2-01/transformer_fullres/history.csv) |

Na rodada GPU, os Transformers também mantêm `latest_checkpoint.pth` para
retomada. Os arquivos `best_model.pth` acima são os checkpoints selecionados
por F1 de validação usados nas avaliações correspondentes.

### Comandos Slurm usados

Os wrappers CPU disponíveis são `run_cnn_npad.slurm`,
`run_transformer_npad.slurm`, `run_transformer_fullres_npad.slurm` e
`run_evaluate_test_npad.slurm`. A avaliação CPU completa foi o job 2319156.
Uma avaliação anterior, job 2312199, incluiu somente CNN e Patch16 e foi
preservada em `resultados/avaliacao-teste/`.

O wrapper GPU
[`run_train_gpu_npad.slurm`](./execucao-npad/run_train_gpu_npad.slurm) solicita
uma GPU na partição `gpu-4-a100`, 8 CPUs, 32 GB e até 6 horas. Ele ativa
`.venv-gpu`, confirma CUDA e aceita `MODEL=cnn|patch16|fullres`. Exemplos de
submissão para uma **nova** rodada com diretório ainda vazio:

```bash
sbatch --export=ALL,MODEL=cnn,GPU_RUN_ID=etapa2-02 execucao-npad/run_train_gpu_npad.slurm
sbatch --export=ALL,MODEL=patch16,GPU_RUN_ID=etapa2-02 execucao-npad/run_train_gpu_npad.slurm
sbatch --export=ALL,MODEL=fullres,GPU_RUN_ID=etapa2-02 execucao-npad/run_train_gpu_npad.slurm
```

O wrapper de avaliação GPU é
[`run_evaluate_gpu_test_npad.slurm`](./execucao-npad/run_evaluate_gpu_test_npad.slurm).
O job executado para a rodada documentada foi:

```bash
sbatch --export=ALL,GPU_RUN_ID=etapa2-01 execucao-npad/run_evaluate_gpu_test_npad.slurm
```

Ele usa threshold 0,5, batch 8, um aquecimento e cinco repetições. A saída da
rodada `etapa2-01` já existe; os avaliadores se recusam a sobrescrever pastas
com resultados existentes. A avaliação CPU/GPU não deve ser repetida no teste
para escolher checkpoints ou ajustar hiperparâmetros.

### Histórico e observações operacionais

- O job 2310469 do Transformer full-resolution CPU foi cancelado pelo limite
  de tempo do Slurm. O job 2312248 completou 27 épocas e encerrou por early
  stopping.
- Os jobs GPU iniciais 2319506, 2319508 e 2319509 falharam antes do treino:
  o ambiente `.venv` tinha PyTorch `2.14.1+cu130`, incompatível com o driver
  CUDA 12.6 do nó. Com `.venv-gpu` e PyTorch `2.14.1+cu126`, os jobs
  2329761, 2329765 e 2329872 treinaram; a avaliação 2329909 também concluiu.
- O job 2329766 tentou gravar novamente na pasta já preenchida do Patch16 e foi
  recusado pelo wrapper; não representa uma falha do treino Patch16 concluído
  no job 2329765.
- O log do treino CNN CPU 2310441 registra treinamento concluído após 40
  épocas e os arquivos salvos, mas o `.err` registra `EOF: command not found`
  ao final do wrapper. Os resultados de treino existem; o status final do job
  Slurm não foi confirmado a partir dos artefatos consultados.
- Os avisos `enable_nested_tensor ... norm_first=True` nos logs Transformer
  não impediram a conclusão dos jobs.
- A primeira CNN local é um experimento histórico separado: seu `history.csv`
  registra melhor F1 de validação 0,7059 na época 25, após 33 épocas. Ela não
  é a baseline usada nas comparações NPAD CPU/GPU.

### Histórico de jobs principais

| Etapa | Job(s) | Evidência |
|---|---|---|
| CNN NPAD CPU | 2310441 | [`.out`](./execucao-npad/resultados/cnn1d/slurm-2310441.out) · [`.err`](./execucao-npad/resultados/cnn1d/slurm-2310441.err) |
| Patch16 CPU | 2311880 | [`.out`](./execucao-npad/resultados/transformer_patch16/slurm-2311880.out) · [`.err`](./execucao-npad/resultados/transformer_patch16/slurm-2311880.err) |
| Full-resolution CPU | 2310469 (timeout), 2312248 | [log do timeout](./execucao-npad/resultados/transformer/slurm-2310469.out) · [log da execução concluída](./execucao-npad/resultados/transformer_fullres_2dias/slurm-2312248.out) |
| Avaliação CPU intermediária | 2312199 | [`.out`](./execucao-npad/slurm-evaluate-test-2312199.out) · [`.err`](./execucao-npad/slurm-evaluate-test-2312199.err) |
| Avaliação CPU dos três modelos | 2319156 | [`.out`](./execucao-npad/slurm-evaluate-test-3-models-2319156.out) · [`.err`](./execucao-npad/slurm-evaluate-test-3-models-2319156.err) |
| Treinos GPU | 2329761, 2329765, 2329872 | [CNN](./execucao-npad/slurm-gpu-stage2-2329761.out) · [Patch16](./execucao-npad/slurm-gpu-stage2-2329765.out) · [full-resolution](./execucao-npad/slurm-gpu-stage2-2329872.out) |
| Avaliação GPU | 2329909 | [`.out`](./execucao-npad/slurm-evaluate-gpu-test-2329909.out) · [`.err`](./execucao-npad/slurm-evaluate-gpu-test-2329909.err) |

## 14. Referências

1. Coughlin, J. L. et al. “Planetary Candidates Observed by *Kepler*. VII.
   The First Fully Uniform Catalog Based on the Entire 48-Month Data Set
   (Q1–Q17 DR24).” *The Astrophysical Journal Supplement Series*, 224(1), 12,
   2016. [https://doi.org/10.3847/0067-0049/224/1/12](https://doi.org/10.3847/0067-0049/224/1/12).
2. Shallue, C. J.; Vanderburg, A. “Identifying Exoplanets with Deep Learning:
   A Five-planet Resonant Chain around Kepler-80 and an Eighth Planet around
   Kepler-90.” *The Astronomical Journal*, 155(2), 94, 2018.
   [https://doi.org/10.3847/1538-3881/aa9e09](https://doi.org/10.3847/1538-3881/aa9e09).
3. Fawaz, H. I. et al. “Deep learning for time series classification: a
   review.” *Data Mining and Knowledge Discovery*, 33, 917–963, 2019.
   [https://doi.org/10.1007/s10618-019-00619-1](https://doi.org/10.1007/s10618-019-00619-1).
4. Vaswani, A. et al. “Attention Is All You Need.” arXiv:1706.03762, 2017.
   [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762).
5. Zerveas, G. et al. “A Transformer-based Framework for Multivariate Time
   Series Representation Learning.” arXiv:2010.02803, 2020.
   [https://arxiv.org/abs/2010.02803](https://arxiv.org/abs/2010.02803).
