# 🧠 ParkinsonCare Vision

**Análise cinemática automatizada do Finger Tapping por visão computacional e redes neurais compactas para apoio à avaliação motora na doença de Parkinson.**

![Python](https://img.shields.io/badge/Python-3.12-blue) ![OpenCV](https://img.shields.io/badge/OpenCV-4.11-green) ![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-1.44.1-red) ![Status](https://img.shields.io/badge/Status-Pesquisa%20experimental-teal)

> Projeto acadêmico desenvolvido no contexto da disciplina de Visão Computacional (PPGTI3007), Programa de Pós-Graduação em Tecnologia da Informação — UFRN, 2026. Ferramenta exclusivamente experimental, sem finalidade diagnóstica.

## Sobre o projeto

O ParkinsonCare Vision investiga a extração automatizada de indicadores cinemáticos do movimento de oposição repetitiva entre polegar e indicador (*finger tapping*). O sistema combina rastreamento de landmarks da mão, processamento de sinais, análise estatística e aprendizado de máquina para estudar associações entre características motoras e escores clínicos de referência.

O objetivo é avaliar a qualidade das medidas automatizadas e investigar a viabilidade de redes neurais compactas para inferência eficiente, sem substituir a avaliação profissional.

## Arquitetura

```mermaid
flowchart TD
 A[Vídeo ou webcam] --> B[OpenCV e MediaPipe Hands]
 B --> C[21 landmarks da mão]
 C --> D[Normalização espacial]
 D --> E[Interpolação e filtro Savitzky-Golay]
 E --> F[Detecção de ciclos]
 F --> G[Sete características cinemáticas]
 G --> H[Análise estatística e validação]
 G --> I[MLP otimizada]
 I --> J[Exportação e inferência NumPy]
 H --> K[Dashboard Streamlit]
 I --> K
```

## Funcionalidades

- Processamento de vídeos e captura por webcam local.
- Rastreamento dos 21 landmarks e geração de vídeos anotados.
- Visualização do sinal original, filtrado e dos ciclos detectados.
- Análise individual e estatística da base científica.
- Comparação entre contagem manual e automática.
- Estimativa experimental de classes de referência por MLP.
- Avaliação da complexidade e eficiência computacional.
- Exportação de modelo compacto para inferência independente do Scikit-learn.
- Interface Streamlit com acesso pela rede local.

## Dataset

Foi utilizado o **HUBU-FIS Finger Tapping Dataset**, disponível no Zenodo: [DOI 10.5281/zenodo.17738775](https://doi.org/10.5281/zenodo.17738775).

Foram processados 234 vídeos, dos quais 233 receberam status OK e foram utilizados na análise preditiva. A validação cruzada considerou o agrupamento por participante (118 participantes nos experimentos de classificação), evitando separar gravações da mesma pessoa entre treino e teste.

Os vídeos originais devem ser obtidos na fonte, observando sua licença e condições de uso. Não publique gravações clínicas ou pessoais sem autorização adequada.

## Metodologia

A distância euclidiana em coordenadas de imagem entre as pontas do polegar (4) e indicador (8) é normalizada pela distância entre o punho (0) e a articulação metacarpofalângica do dedo médio (9):

$$d_t = \\frac{\\|p_4(t)-p_8(t)\\|_2}{\\|p_0(t)-p_9(t)\\|_2}$$

Pequenas lacunas internas de até aproximadamente 0,2 s são interpoladas. O sinal é suavizado com Savitzky–Golay de ordem 2, com meia janela nominal de 0,075 s. A detecção de mínimos utiliza proeminência adaptativa (máximo entre 0,03 e 10% da diferença P95–P5) e distância mínima de 0,18 s. Ciclos completos são identificados entre mínimos consecutivos com um máximo intermediário válido.

As sete entradas dos classificadores são:

| Característica | Descrição |
|---|---|
| Amplitude média | Abertura normalizada por ciclo |
| Velocidade média | Deslocamento normalizado de abertura e fechamento por unidade de tempo |
| Frequência | Inverso do intervalo médio entre ciclos |
| Intervalo médio | Duração média dos ciclos |
| Variabilidade temporal | Coeficiente de variação dos intervalos |
| Decremento de amplitude | Variação relativa entre terços inicial e final |
| Decremento de velocidade | Variação relativa entre terços inicial e final |

Registros com detecção inferior a 80% ou menos de três ciclos são sinalizados para revisão. Decrementos podem estar ausentes quando não há ciclos suficientes ou o sinal está fragmentado.

## Resultados experimentais

### Processamento e validação

| Indicador | Resultado |
|---|---:|
| Vídeos processados | 234 |
| Registros OK | 233 |
| Taxa média de detecção | 99,76% |
| Tempo médio de processamento por vídeo | 22,25 s |
| Amostra de contagem manual | 20 vídeos |
| MAE | 2,50 ciclos |
| RMSE | 3,33 ciclos |
| Spearman entre contagens | 0,9688 |
| Viés Bland–Altman | +0,30 ciclo |
| Limites de concordância | −6,37 a +6,97 ciclos |

A análise de sensibilidade encontrou uma configuração alternativa com MAE de 2,35 ciclos na mesma amostra exploratória. A configuração original foi preservada para evitar ajuste exclusivo à amostra de validação. A filtragem reduz oscilações do sinal, mas não constitui uma medição isolada do jitter dos landmarks.

### Associação com os escores clínicos

| Característica | Spearman (ρ) |
|---|---:|
| Velocidade média | −0,6559 |
| Amplitude média | −0,5827 |
| Frequência | −0,2550 |
| Intervalo médio | +0,2550 |
| Variabilidade temporal | +0,5885 |
| Decremento de amplitude | +0,1282 |
| Decremento de velocidade | +0,0902 |

Correlações descritivas por gravação, sem implicação causal ou longitudinal.

### Aprendizado de máquina

| Modelo | Acurácia | F1 macro | Kappa quadrático | MAE |
|---|---:|---:|---:|---:|
| MLP inicial | 60,09% | 55,77% | 0,6410 | 0,4893 |
| Random Forest | 66,95% | 60,19% | 0,7300 | 0,3691 |
| Regressão logística | 65,24% | 62,03% | 0,7371 | 0,3820 |
| MLP otimizada | 63,52% | 59,01% | 0,6896 | 0,4292 |

A otimização utilizou validação cruzada aninhada agrupada por participante. As métricas da MLP otimizada representam o procedimento de seleção, não exclusivamente a arquitetura final ajustada na base completa. Alguns ajustes apresentaram avisos de convergência. Os modelos tradicionais superaram a MLP em diferentes indicadores.

### Eficiência computacional

A arquitetura final selecionada é **7 → 8 → 4**, com ativação tanh, Adam, alpha=1 e máximo de 2.000 iterações.

| Indicador | MLP inicial | MLP otimizada |
|---|---:|---:|
| Parâmetros treináveis | 300 | 100 |
| Latência média | 2,9176 ms | 2,8047 ms |
| Pico de memória rastreada pelo Python | 41,04 KiB | 34,20 KiB |
| Arquivo serializado | 10,88 KiB | 22,50 KiB |

### Exportação compacta

| Indicador | Scikit-learn otimizada | NumPy |
|---|---:|---:|
| Tamanho | 22,50 KiB | 3,14 KiB |
| Latência média | 6,5424 ms | 0,2615 ms |
| Parâmetros | 100 | 100 |

- Redução de parâmetros em relação à MLP inicial: **66,67%**.
- Redução do tamanho serializado em relação à MLP otimizada: **86,04%**.
- Aceleração média no experimento de exportação: **25,02×**.
- Concordância entre implementações: **100% nos 233 registros testados**, com erro máximo observado de zero nas probabilidades.

A concordância não significa acurácia clínica de 100%. Os tempos dos dois benchmarks correspondem a experimentos distintos e não incluem a extração de características dos vídeos. O tamanho do arquivo não inclui o ambiente de execução. A implantação embarcada ainda não foi validada.

## Instalação

Requisitos: Python 3.12, ambiente virtual e dependências registradas no `requirements.txt` da execução final.

```powershell
# Após clonar o repositório, execute na pasta do projeto
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Dependências principais: NumPy, pandas, OpenCV contrib, MediaPipe, SciPy, Matplotlib, Plotly, Scikit-learn, Streamlit e joblib. FFmpeg é opcional para reprodução de vídeos anotados em H.264 no navegador.


## 🚀 Instalação e execução

### 1. Pré-requisitos

Antes de executar o projeto, certifique-se de possuir:

- Python 3.12 (versão utilizada no desenvolvimento: 3.12.10);
- Git;
- Visual Studio Code (opcional);
- Webcam (opcional, para avaliações em tempo real);
- FFmpeg (opcional, para reprodução dos vídeos com landmarks no navegador).

### 2. Criar o ambiente virtual

```bash
python -m venv .venv
```

### 3. Ativar o ambiente virtual

**Windows — PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

Caso ocorra um erro de permissão:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**Windows — CMD:**

```cmd
.venv\Scripts\activate.bat
```
### 4. Atualizar o gerenciador de pacotes

```bash
python -m pip install --upgrade pip
```

### 5. Instalar as dependências

Todas as dependências do projeto estão especificadas no arquivo `requirements.txt`.

```bash
python -m pip install -r requirements.txt
```

### 6. Verificar as dependências

```bash
python -m pip check
```

Para verificar a importação das principais bibliotecas:

```bash
python -c "import cv2, mediapipe, numpy, pandas, streamlit, sklearn, scipy, plotly; print('Dependencias instaladas com sucesso!')"
```

### 7. Executar o ParkinsonCare Vision

```bash
python -m streamlit run dashboard.py
```

O sistema estará disponível em:

http://localhost:8501

O dashboard requer o arquivo `dataset_cinematico.csv` e os resultados experimentais correspondentes às funcionalidades utilizadas.

### 8. Acessar por outros dispositivos

Para disponibilizar o sistema em uma rede local confiável:

```bash
python -m streamlit run dashboard.py --server.address 0.0.0.0
```

Identifique o endereço IP do computador servidor.

No Windows:

```powershell
ipconfig
```

No Linux:

```bash
hostname -I
```

Em outro dispositivo conectado à mesma rede, acesse:

http://IP_DO_COMPUTADOR:8501

A captura pela webcam local utiliza a câmera do computador que executa o Streamlit. Para utilizar vídeos gravados em outros dispositivos, utilize a funcionalidade de upload.

Não exponha o sistema à internet sem implementar autenticação e mecanismos de proteção dos dados.

### 9. Encerrar a aplicação

No terminal, pressione:

`Ctrl + C`

Para desativar o ambiente virtual:

```bash
deactivate
```

---

## 📊 Reprodução dos experimentos científicos

Para reproduzir os experimentos, obtenha previamente o dataset HUBU-FIS Finger Tapping:

https://doi.org/10.5281/zenodo.17738775

Organize os arquivos na pasta `dataset/`, respeitando a estrutura esperada pelos scripts e as condições de uso da base.

### Inspeção do dataset

```bash
python inspecionar_dataset.py
```

### Extração das características cinemáticas

```bash
python extrair_caracteristicas.py --limite 0
```

### Análise estatística

```bash
python analise_estatistica.py
```

### Validação experimental

```bash
python validacao.py
```

Após preencher as contagens manuais necessárias:

```bash
python analise_validacao.py
```

### Avaliação da filtragem

```bash
python avaliar_filtragem.py
```

### Análise de sensibilidade

```bash
python analise_sensibilidade.py
```

### Treinamento dos classificadores

```bash
python treinar_mlp.py
```

### Otimização da rede neural

Busca reduzida de hiperparâmetros:

```bash
python otimizar_mlp.py --rapido
```

Busca completa:

```bash
python otimizar_mlp.py
```

### Benchmark computacional

```bash
python benchmark_modelos.py
```

### Exportação da rede neural compacta

```bash
python exportar_modelo_leve.py
```

### Visualização dos resultados

```bash
python -m streamlit run dashboard.py
```

Os resultados serão armazenados nos respectivos diretórios experimentais do projeto.

---


## Execução e reprodução

Organize os vídeos e o arquivo `fis_diagnostic.csv` na pasta `dataset/`, conforme os caminhos esperados pelos scripts.

```powershell
python inspecionar_dataset.py
python extrair_caracteristicas.py --limite 0
python analise_estatistica.py
```

A validação manual exige o preenchimento das contagens de referência antes da análise. Consulte os argumentos e arquivos de entrada de `validacao.py` e `analise_validacao.py`.

```powershell
python avaliar_filtragem.py
python analise_sensibilidade.py
python treinar_mlp.py
python otimizar_mlp.py --rapido
python benchmark_modelos.py
python exportar_modelo_leve.py
```

Para abrir o dashboard:

```powershell
python -m streamlit run dashboard.py
```

Acesse http://localhost:8501. Para acesso por outro dispositivo na mesma rede confiável:

```powershell
python -m streamlit run dashboard.py --server.address 0.0.0.0
```

Use o endereço IP local do computador seguido de `:8501`. A webcam local abre no computador servidor; no celular, utilize o envio de vídeo. Não exponha a aplicação sem autenticação à internet, especialmente quando houver gravações pessoais.

## Organização do projeto

```text
parkinsonVision/
├── dashboard.py
├── inspecionar_dataset.py
├── extrair_caracteristicas.py
├── avaliar_novo_video.py
├── analise_estatistica.py
├── validacao.py
├── analise_validacao.py
├── avaliar_filtragem.py
├── analise_sensibilidade.py
├── treinar_mlp.py
├── otimizar_mlp.py
├── benchmark_modelos.py
├── exportar_modelo_leve.py
├── inferencia_leve.py
├── requirements.txt
├── README.md
├── dataset/                         # Dados obtidos separadamente
├── resultados_cinematicos/
├── resultados_estatisticos/
├── resultados_validacao/
├── resultados_filtragem/
├── resultados_sensibilidade/
├── resultados_classificacao/
├── resultados_mlp_otimizada/
├── resultados_benchmark/
├── resultados_modelo_leve/
└── novas_avaliacoes/                 # Dados locais privados
```

## Limitações e trabalhos futuros

O estudo é exploratório e transversal. A estimativa de classes não substitui o escore atribuído por profissional de saúde. A validação manual possui amostra reduzida, e os resultados dependem da qualidade da captura, do protocolo e da visibilidade da mão. As probabilidades da MLP não foram calibradas clinicamente. A generalização externa, a avaliação longitudinal e a execução em dispositivos embarcados requerem estudos adicionais.

Perspectivas: validação externa independente, avaliação de robustez a diferentes câmeras, comparação com sensores vestíveis e investigação de arquiteturas leves para Edge AI.

## Referências e recursos

- HUBU-FIS Finger Tapping Dataset. https://doi.org/10.5281/zenodo.17738775
- Goetz et al. (2008). Movement Disorder Society-sponsored revision of the Unified Parkinson's Disease Rating Scale (MDS-UPDRS). *Movement Disorders*. https://doi.org/10.1002/mds.22340
- Bland e Altman (1986). Statistical methods for assessing agreement between two methods of clinical measurement. *The Lancet*. https://doi.org/10.1016/S0140-6736(86)90837-8
- Savitzky e Golay (1964). Smoothing and Differentiation of Data by Simplified Least Squares Procedures. *Analytical Chemistry*. https://doi.org/10.1021/ac60214a047
- MediaPipe: https://github.com/google-ai-edge/mediapipe
- Scikit-learn: https://scikit-learn.org/
- Streamlit: https://streamlit.io/

## Autoria e licença

**Edjane Mikaelly Silva de Azevêdo** - Programa de Pós-Graduação em Tecnologia da Informação, Universidade Federal do Rio Grande do Norte (UFRN).

Projeto acadêmico de Visão Computacional - 2026.

## Aviso científico

O ParkinsonCare Vision é uma ferramenta de pesquisa experimental. Não realiza diagnóstico clínico, não substitui avaliações médicas e não deve ser utilizado isoladamente para decisões terapêuticas.

## Conjunto de dados - HUBU-FIS Finger Tapping

Para o desenvolvimento e a avaliação experimental do ParkinsonCare Vision, foi utilizado o conjunto de dados HUBU-FIS Finger Tapping Dataset, disponibilizado na plataforma Zenodo.

O conjunto de dados é composto por 234 gravações em vídeo de pacientes diagnosticados com a doença de Parkinson, realizando o teste padronizado de Finger Tapping, uma avaliação motora  utilizada em contextos clínicos e científicos.

Os vídeos foram coletados no âmbito de um estudo colaborativo entre pesquisadores da Universidade de Burgos e do Hospital Universitário de Burgos, na Espanha, financiado pelo projeto PI19/00670 do Ministério da Ciência, Inovação e Universidades e do Instituto de Saúde Carlos III.

De acordo com os autores, todas as gravações foram obtidas mediante aprovação ética e consentimento informado dos participantes.

Autores e responsáveis pelo conjunto de dados

**Javier Amo-Salas** - Curadoria dos dados. [ORCID](https://orcid.org/0009-0004-7037-0856)
**Álvaro García-Bustillo** - Coleta dos dados. [ORCID](https://orcid.org/0000-0003-2561-1003)
**Esther Cubo** - Supervisão da pesquisa. [ORCID](https://orcid.org/0000-0003-0018-1182)

## Link para acesso ao conjunto de dados

**Plataforma:** Zenodo
**Dataset:** HUBU-FIS Finger Tapping
**Repositório:** https://zenodo.org/records/17738775


