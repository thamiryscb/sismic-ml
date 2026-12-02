# Machine Learning aplicado à Segmentação Sísmica e Generalização entre Bacias

## 1. Sobre o projeto

Este projeto apresenta uma aplicação de técnicas de Machine Learning não supervisionado a dados sísmicos reais das bacias sedimentares do Jequitinhonha e de Campos.

São utilizados os algoritmos K-means e Gaussian Mixture Model (GMM) para identificar agrupamentos de amostras sísmicas com características semelhantes, considerando amplitude normalizada, envelope e as coordenadas seno e cosseno da fase instantânea.

O principal diferencial do trabalho consiste na avaliação da capacidade de generalização dos modelos, treinados exclusivamente com dados da Bacia do Jequitinhonha e posteriormente aplicados à Bacia de Campos, sem reajuste dos parâmetros aprendidos.

O projeto foi desenvolvido no contexto acadêmico da Universidade Federal do Rio Grande do Norte (UFRN).

## 2. Objetivos

### Objetivo geral

Desenvolver e avaliar modelos de Machine Learning não supervisionado para segmentação de dados sísmicos reais, investigando sua capacidade de generalização entre diferentes bacias sedimentares.

### Objetivos específicos

- Realizar a análise exploratória dos dados sísmicos.
- Extrair e analisar atributos sísmicos.
- Implementar os algoritmos K-means e GMM.
- Investigar diferentes configurações de hiperparâmetros.
- Comparar quantitativamente e visualmente os agrupamentos.
- Avaliar os modelos utilizando dados de validação interna.
- Investigar a generalização dos modelos para a Bacia de Campos.
- Comparar o desempenho computacional dos algoritmos.

## 3. Conjuntos de dados

São utilizados dados sísmicos reais no formato SEG-Y.

| Característica | Jequitinhonha | Campos |
|---|---:|---:|
| Número de traços | 12.060 | 9.552 |
| Amostras por traço | 1.001 | 1.501 |
| Intervalo de amostragem | 4 ms | 4 ms |
| Finalidade | Treinamento, ajuste e validação interna | Teste externo |

Os traços do Jequitinhonha são divididos em três blocos contíguos sem CDPs compartilhados. As proporções abaixo são metas e os cortes são ajustados aos limites dos CDPs:

- Treinamento: 64% dos traços.
- Ajuste de hiperparâmetros: 16% dos traços.
- Validação interna: 20% dos traços.

Os dados da Bacia de Campos são reservados para a avaliação externa dos modelos.

Os arquivos sísmicos originais não estão incluídos no repositório devido ao tamanho dos arquivos e à necessidade de verificar suas condições de redistribuição.

## 4. Metodologia

### 4.1. Pré-processamento e extração de atributos

Inicialmente, são realizados o carregamento, a análise exploratória e a normalização individual dos traços sísmicos.

A extração de atributos considera:

- Amplitude.
- Envelope instantâneo.
- Fase instantânea.
- Frequência instantânea.
- RMS.
- Variância local.

A amostragem quantitativa se limita à janela temporal comum aos dois arquivos (0–4.000 ms nos dados locais). Em cada traço, a máscara exclui margens zeradas antes da primeira e depois da última amostra não nula. Zeros internos permanecem elegíveis. A extração por Hilbert usa o traço completo, enquanto a segmentação visual cobre todo o trecho ativo e atribui `-1` às amostras mascaradas.

O treinamento usa amplitude, envelope, seno da fase e cosseno da fase. O padronizador é ajustado exclusivamente no treino e usa um fator de escala comum para o par circular.

### 4.2. K-means

O algoritmo K-means é utilizado para identificar agrupamentos a partir da minimização das distâncias quadráticas entre as amostras e seus respectivos centroides.

São considerados:

- Inicialização k-means++.
- Diferentes números de clusters, variando entre 2 e 9.
- Método do cotovelo.
- Coeficiente de Silhouette.
- Caracterização estatística dos centroides.
- Distribuição percentual dos agrupamentos.
- Segmentação sísmica.

### 4.3. Gaussian Mixture Model (GMM)

O GMM representa os dados por meio de uma combinação de distribuições gaussianas multivariadas.

São considerados:

- Matrizes de covariância completas.
- Diferentes números de componentes, variando entre 2 e 12.
- Algoritmo Expectation-Maximization (EM).
- Critério de Informação de Akaike (AIC).
- Critério de Informação Bayesiano (BIC) no treino.
- Seleção pela maior log-verossimilhança média no bloco de ajuste entre os modelos convergentes. O notebook sinaliza se a escolha cai no limite da faixa avaliada.
- Probabilidades de pertencimento.
- Entropia normalizada.
- Segmentação sísmica probabilística por atribuição à componente de maior probabilidade.

### 4.4. Validação interna

Os modelos são avaliados utilizando amostras da Bacia do Jequitinhonha provenientes de traços que não participaram do treinamento ou da seleção de hiperparâmetros.

A avaliação considera:

- Coeficiente de Silhouette.
- Índice Davies-Bouldin.
- Índice Calinski-Harabasz.
- Adjusted Rand Index (ARI).
- Normalized Mutual Information (NMI).
- Distribuição percentual dos agrupamentos.
- Comparação dos algoritmos com o mesmo número de clusters.
- Comparação visual das segmentações sísmicas.
- Avaliação em três sub-blocos de CDPs e comparação da fase escalar com a circular no mesmo K.

### 4.5. Generalização entre bacias

Os modelos treinados na Bacia do Jequitinhonha são aplicados aos dados da Bacia de Campos, mantendo fixos os parâmetros dos algoritmos e do padronizador.

São analisados:

- Variação das métricas de agrupamento.
- Mudanças nas distribuições dos clusters.
- Distância de variação total.
- Distância aos centroides do K-means.
- Log-verossimilhança do GMM.
- Probabilidades de pertencimento e entropia.
- Identificação exploratória de amostras atípicas com limiares calibrados no bloco de ajuste do Jequitinhonha.
- Comparação visual das segmentações.

### 4.6. Desempenho computacional

A comparação mede o treinamento, o fluxo completo de segmentação nas duas bacias e a mediana da predição isolada em cinco repetições na mesma matriz de Campos. Os tempos dependem do ambiente e das configurações selecionadas.

## 5. Tecnologias utilizadas

- Python
- Jupyter Notebook
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Visual Studio Code
- Git e GitHub

## 6. Estrutura do projeto

Principais arquivos e diretórios:

```text
sismic-ml/
│
├── data/
│   ├── raw/
│   │   ├── jequitinhonha.sgy
│   │   └── campos.sgy
│   └── processed/
│
├── notebooks/
│   └── seismic_generalization.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── features.py
│   ├── preprocessing.py
│   ├── models.py
│   └── evaluation.py
├── tests/
│
├── models/
├── results/
│
├── .gitignore
├── .gitattributes
├── requirements.txt
└── README.md
```

### Descrição dos arquivos

| Arquivo | Descrição |
|---|---|
| `seismic_generalization.ipynb` | Notebook principal contendo a metodologia, os experimentos e as análises |
| `data_loader.py` | Funções auxiliares para carregamento dos dados SEG-Y |
| `features.py` | Normalização e extração dos atributos sísmicos |
| `preprocessing.py` | Divisão por CDP, máscara de sinal, amostragem e segmentação por blocos |
| `models.py` | Padronização dos atributos com escala comum para a fase circular |
| `evaluation.py` | Métricas de agrupamento |
| `tests/` | Verificações do fluxo usando dados sintéticos |
| `requirements.txt` | Dependências necessárias para execução do projeto |
| `.gitignore` | Configuração dos arquivos excluídos do versionamento |
| `.gitattributes` | Configuração dos filtros de versionamento dos notebooks |

Os diretórios de dados, modelos e resultados podem não estar presentes na versão disponibilizada no GitHub, pois parte desses arquivos é mantida exclusivamente no ambiente local.

## 7. Como executar o projeto

### 7.1. Clonar o repositório

```bash
git clone https://github.com/thamiryscb/sismic-ml.git
cd sismic-ml
```

### 7.2. Criar um ambiente virtual

A revisão foi executada com Python 3.14.5 no Windows. O arquivo de dependências registra as versões diretas desse ambiente.

```bash
python -m venv .venv
```

No Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

No Linux ou macOS:

```bash
source .venv/bin/activate
```

### 7.3. Instalar as dependências

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 7.4. Disponibilizar os dados sísmicos

Crie o diretório `data/raw/`, caso ele não exista, e insira os arquivos SEG-Y com os seguintes nomes:

```text
data/raw/jequitinhonha.sgy
data/raw/campos.sgy
```

Os arquivos originais devem ser obtidos separadamente.

### 7.5. Abrir o projeto no Visual Studio Code

Na pasta principal do projeto, execute:

```bash
code .
```

Certifique-se de que as extensões Python e Jupyter estejam instaladas no Visual Studio Code.

### 7.6. Executar o notebook

Abra o arquivo:

```text
notebooks/seismic_generalization.ipynb
```

Selecione o kernel Python correspondente ao ambiente virtual `.venv`.

Execute o notebook a partir da raiz do projeto ou da pasta `notebooks/`.

Em seguida, utilize a opção **Run All** para executar todas as células sequencialmente.

A execução realiza o carregamento dos dados, o pré-processamento, o treinamento dos modelos, a validação interna, a generalização entre bacias e a geração das figuras.

### 7.7. Executar os testes do código

A partir da raiz do projeto, com o ambiente virtual ativo:

```bash
python -m unittest discover -s tests -v
```

Os testes usam dados sintéticos e dispensam os arquivos SEG-Y.

## 8. Organização do notebook

| Etapa | Descrição |
|---:|---|
| 1 | Introdução |
| 2 | Configurações e bibliotecas |
| 3 | Carregamento dos dados sísmicos |
| 4 | Análise exploratória |
| 5 | Extração dos atributos sísmicos |
| 6 | Separação e pré-processamento dos dados |
| 7 | Seleção e preparação dos atributos |
| 8 | Aplicação do K-means |
| 9 | Aplicação do GMM |
| 10 | Validação interna e comparação dos modelos |
| 11 | Generalização para a Bacia de Campos |
| 12 | Análise do desempenho computacional |

## 9. Resultados e visualizações

O notebook permite gerar:

- Gráficos de amplitude e atributos sísmicos.
- Gráficos do método do cotovelo e da Silhouette.
- Gráficos dos critérios AIC e BIC.
- Caracterização estatística dos agrupamentos.
- Visualizações bidimensionais e tridimensionais.
- Mapas de segmentação sísmica.
- Visualizações individuais dos clusters.
- Comparação das métricas de validação interna.
- Comparação da generalização entre as bacias.
- Análise das probabilidades e incertezas.
- Comparação dos tempos de execução.

O notebook versionado vem sem saídas. Para limpar automaticamente as saídas locais em novos commits, configure o filtro com `python -m nbstripout --install`.

## 10. Limitações

Os agrupamentos identificados representam similaridades matemáticas entre atributos sísmicos, não constituindo diretamente uma classificação geológica validada.

Diferenças observadas entre as bacias podem decorrer tanto de características geológicas quanto de condições de aquisição e processamento dos dados.

A normalização individual dos traços reduz diferenças de escala e limita a interpretação das amplitudes absolutas. A regra das margens zeradas é uma aproximação do trecho ativo. Mutes internos e diferenças de aquisição exigem confirmação no arquivo de origem. O recorte temporal harmoniza o intervalo avaliado, preservando os traços completos para a extração por Hilbert.

A validação externa cobre os dois registros disponíveis e tem caráter exploratório. Campos foi visualizado na análise exploratória. As métricas geométricas descrevem os agrupamentos no espaço de atributos e a concordância entre algoritmos mede a semelhança entre suas partições.

## 11. Contexto acadêmico

Projeto desenvolvido no âmbito da graduação em Engenharia de Computação da Universidade Federal do Rio Grande do Norte (UFRN), envolvendo Machine Learning, processamento de sinais e análise de dados geofísicos.

## Verificações de robustez

Execute `python scripts/check_robustness.py` na raiz do projeto. O script gera tabelas em `results/metrics/` com três sementes de inicialização (42, 43 e 44), comparação com e sem máscara usando amostras de avaliação fixas, comparação da janela comum com a janela completa de Campos e busca do GMM em 12, 14, 16, 20 e 24 componentes. Treino e ajuste usam 100.000 e 20.000 amostras. As métricas geométricas usam 5.000 amostras. As sementes variam a inicialização dos modelos, mantendo a amostragem fixa.

O parâmetro `mask_margins` permite ativar ou desativar a máscara nas funções de amostragem e segmentação. O padrão é ativo. A auditoria dos cabeçalhos identificou início de mute entre 910 e 2.281 ms no Jequitinhonha. Em 99,85% dos traços ativos, a primeira amplitude não nula está a até 4 ms desse campo. Há 403 traços totalmente zerados. Em Campos, os campos de mute são zero e não documentam a origem das margens zeradas.

O cabeçalho textual de Campos identifica a linha 056-419A e organização por registro. O do Jequitinhonha é genérico e menciona o Center for Wave Phenomena. Esses arquivos, isoladamente, não permitem reconstruir todo o histórico de processamento ou estabelecer equivalência geológica entre janelas temporais.


### Resultados das verificações controladas

As 12 configurações de máscara, modelo e semente convergiram. Foram produzidas 48 avaliações nas quatro amostras fixas. A tabela mostra a média da Silhouette entre três sementes, com K=5 no K-means e 12 componentes no GMM.

| Modelo | Máscara no treino | Validação ativa | Campos, 0–4 s | Campos, janela completa |
|---|---|---:|---:|---:|
| K-means | Ativa | 0,3906 | 0,3582 | 0,3707 |
| K-means | Desativada | 0,3765 | 0,3493 | 0,3505 |
| GMM | Ativa | 0,2251 | 0,1699 | 0,1959 |
| GMM | Desativada | 0,2340 | 0,0414 | 0,0599 |

A máscara favoreceu a Silhouette externa média dos dois modelos nesse protocolo. O GMM sem máscara obteve média ligeiramente maior na validação ativa, com sobreposição dos intervalos entre sementes. A sensibilidade à inicialização foi maior no GMM. Essas três repetições descrevem a variabilidade observada e não constituem um intervalo de confiança.

A busca adicional convergiu para todos os candidatos. A log-verossimilhança média no ajuste foi 0,6813, 0,9530, 1,3649, 2,1654 e 2,5938 para 12, 14, 16, 20 e 24 componentes. O melhor candidato foi 24 e continua no limite da faixa examinada. O notebook principal conserva 12 como configuração de referência para as comparações controladas. A busca adicional é apresentada na seção 13 e permanece uma análise de sensibilidade, sem afirmar que um ótimo global foi identificado.

A comparação das janelas de Campos altera também a população amostrada. Os resultados são uma verificação de sensibilidade ao intervalo temporal. A equivalência geológica das janelas e o histórico completo de processamento continuam exigindo documentação de origem.
