# Classificação de Felinos Silvestres — Pipeline Experimental e Inferência (PyTorch)

Projeto de **Pesquisa & Desenvolvimento (P&D)** em Visão Computacional e Deep Learning. Classifica imagens em **10 espécies de felinos silvestres** a partir do dataset *Cats in the Wild* (Kaggle: `gpiosenka/cats-in-the-wild-image-classification`).

O repositório reúne o pipeline completo: preparação dos dados, três estratégias de modelagem, avaliação, monitoramento de hardware, comparação entre execuções e uma bancada interativa de inferência.

| Recurso | Link |
|---|---|
| Aplicação de inferência (Streamlit) | https://felinos-mobilenet-ft.streamlit.app/ |
| Relatórios técnicos (GitHub Pages) | https://dsci-apprentice.github.io/residencia-visao-computacional/ |

## Sumário

1. [Estrutura do repositório](#1-estrutura-do-repositório)
2. [Ambiente](#2-ambiente)
3. [Modelagem e resultados](#3-modelagem-e-resultados)
4. [Como reproduzir](#4-como-reproduzir)
5. [Aplicação de inferência](#5-aplicação-de-inferência)
6. [Notas sobre os experimentos](#6-notas-sobre-os-experimentos)

## 1. Estrutura do repositório

Todos os caminhos abaixo são relativos à pasta `projetos/projeto-cnn-gatitos/`.

```text
projeto-cnn-gatitos/
├── 01_explorar_dataset.py             # inspeção do dataset e caracterização visual
├── 02_redividir_dados.py              # divisão por espécie em train / valid / test
├── 03_data_augmentation.py            # estratégias de aumento e pré-processamento
├── 04_carregamento_dataset.py         # dataloaders e pipeline de tensores pytorch
├── 05_modelo_cnn.py                   # arquitetura cnn baseline (treinamento do zero)
├── 06_treinar_modelo.py               # loop de treinamento, checkpoints e tempos
├── 07_avaliar_modelo.py               # avaliação estatística e métricas por classe
├── 08_monitoramento_hardware.py       # metadados de hardware e sistema operacional
├── 09_transfer_learning_mobilenet.py  # mobilenetv2 com camadas congeladas
├── 10_fine_tuning_mobilenet.py        # mobilenetv2 com fine-tuning
├── 11_comparacao_modelos.py           # consolidação comparativa dos três modelos
├── 12_teste_externo_cnn.py            # avaliação de generalização em conjunto externo
├── app_streamlit.py                   # bancada interativa de inferência
├── index.html                         # portal de acesso aos relatórios
├── levantamento_projeto.py            # levantamento de arquivos do projeto
├── inventario_essencial.json          # inventário gerado pelo levantamento
├── scripts_documentacao/              # geração dos relatórios html
├── outputs/                           # checkpoints, gráficos e métricas por sistema operacional
├── relatorios/                        # relatórios técnicos em html e json
├── dados_reorganizados/               # gerada pelo 02: train/, valid/ e test/ (não versionada)
├── venv/                              # ambiente virtual local (não versionado)
└── requirements.txt                   # dependências com versões fixadas
```

## 2. Ambiente

O projeto foi desenvolvido com **Python 3.12**. As dependências estão com versões fixadas no `requirements.txt`. Execute os comandos a seguir **dentro da pasta do projeto**.

### Windows (PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Se o PowerShell bloquear a ativação, execute uma vez:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Linux (Bash)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

O `requirements.txt` instala o PyTorch na versão de CPU disponível no PyPI. Para usar GPU, instale a build correspondente ao seu CUDA antes do restante das dependências.

## 3. Modelagem e resultados

### Estratégias

As imagens foram redimensionadas para `128x128`, em três canais (`RGB`), com normalização pelas estatísticas do ImageNet.

| Estratégia | Abordagem | Implementação |
|---|---|---|
| CNN Customizada | Treinamento do zero (*baseline*) | `05_modelo_cnn.py` |
| MobileNetV2 | Transfer Learning com extrator congelado | `09_transfer_learning_mobilenet.py` |
| MobileNetV2 | Fine-Tuning das camadas finais (`features[14:]`) | `10_fine_tuning_mobilenet.py` |

O Fine-Tuning usa Adam, taxa de aprendizado `1e-4`, batch de 32, 10 épocas, espelhamento horizontal no treino e semente `42`.

### Resultados na divisão atual

Os valores vêm dos relatórios JSON de cada modelo, gerados pelo pipeline de execução no Windows. São métricas de **validação**.

| Estratégia | Acurácia de validação | Tempo total |
|---|---|---|
| CNN Customizada (do zero) | 75,21% | 30,6 min |
| MobileNetV2 (Transfer Learning) | 91,60% | 24,6 min |
| MobileNetV2 (Fine-Tuning) | 93,28% | 7,39 min |

Na execução do Fine-Tuning, a melhor época foi a **7 de 10**.

### Execução anterior (divisão antiga)

Antes da revisão do script `02`, os resultados foram gerados com outra divisão dos dados. Eles são mantidos apenas como registro e não devem ser comparados com a tabela acima.

| Execução | Máquina | PyTorch | Acurácia de validação | Melhor época | Tempo total |
|---|---|---|---|---|---|
| Windows | Intel, 8 núcleos, CPU | 2.15.0+cpu | 94,96% | 10 / 10 | 27,45 min |
| Linux | Outra máquina, 8 núcleos, CPU | 2.15.0+cu132 | 92,44% | 7 / 10 | 19,60 min |

### Modelo de referência

A estratégia **MobileNetV2 com Fine-Tuning** é o modelo usado na aplicação de inferência. Os pesos disponíveis no repositório são os da execução atual no Windows, com 93,28% de acurácia de validação. Não há, no repositório, uma avaliação em conjunto de teste para esse modelo.

## 4. Como reproduzir

Execute os passos a seguir a partir da pasta do projeto (`projetos/projeto-cnn-gatitos`), com o ambiente da seção 2 ativado. Os scripts usam caminhos relativos à pasta de execução.

**1. Gerar `dados_reorganizados/`.**

```bash
python 02_redividir_dados.py
```

O script baixa o dataset `gpiosenka/cats-in-the-wild-image-classification` pelo `kagglehub`, o que pode exigir credenciais do Kaggle. Em seguida, reúne as imagens de cada espécie, ordena a lista e a divide em 80% para treino, 10% para validação e 10% para teste, com semente `42`. As cópias vão para `dados_reorganizados/train/`, `valid/` e `test/`, com o nome prefixado pela pasta de origem (por exemplo, `train_1.jpg`).

Se `dados_reorganizados/` já existir, o script a apaga inteira antes de recriá-la.

**2. Treinar o Fine-Tuning.**

```bash
python 10_fine_tuning_mobilenet.py
```

O treino usa apenas `train/` e `valid/`. Os arquivos de `outputs/<sistema>/03_fine_tuning/runs/run_001/` são sobrescritos a cada execução.

**3. Abrir a aplicação.**

```bash
streamlit run app_streamlit.py
```

## 5. Aplicação de inferência

A aplicação está disponível online em https://felinos-mobilenet-ft.streamlit.app/ e pode ser executada localmente com o comando acima. A inferência roda em **CPU**.

### Funcionalidades

- **Upload de imagens** em JPG, JPEG ou PNG.
- **Classificação multiclasse** entre as 10 espécies.
- **Confiança Top-1** e **margem sobre o Top-2**, em pontos percentuais.
- **Ranking Top-3** e **distribuição completa** das probabilidades.
- **Acurácia de validação** do checkpoint selecionado.

### Comportamento

- **Checkpoints:** a aplicação lista todos os arquivos `.pth` dentro de `outputs/`. Hoje há apenas um: `outputs/windows/03_fine_tuning/runs/run_001/mobilenet_fine_tuning.pth`.
- **Acurácia exibida:** lida do `10_relatorio_fine_tuning.json` na mesma pasta do checkpoint.
- **Classes:** a lista vem das subpastas de `dados_reorganizados/train/`, ou do cache do kagglehub, se essa pasta não existir. Sem nenhuma das duas, a aplicação usa as 10 espécies padrão.
- **Verificação de classes:** se o número de classes configuradas for diferente do esperado pelo checkpoint, a aplicação mostra um aviso e não executa a predição.
- **Pré-processamento:** a imagem é convertida para RGB e redimensionada para `128x128`, sem preservar a proporção original.

## 6. Notas sobre os experimentos

- **Métricas de validação.** A acurácia reportada para o Fine-Tuning é de validação. A mesma métrica foi usada para escolher o melhor checkpoint, por isso ela tende a ser um pouco otimista. O repositório não traz uma avaliação em conjunto de teste para esse modelo.
- **Divisão dos dados.** A versão anterior do `02` copiava as imagens com o nome original. Como o dataset traz `train/`, `valid/` e `test/` com nomes repetidos, uma imagem podia sobrescrever outra sem aviso. A versão atual prefixa os nomes e interrompe a execução se encontrar nomes repetidos dentro de uma mesma classe.
- **Reprodutibilidade da divisão.** Com os mesmos arquivos de origem e a mesma semente, a lista é ordenada antes do embaralhamento, o que torna a divisão repetível em uma mesma máquina. Essa repetibilidade entre máquinas ainda não foi verificada.
- **Número de épocas.** O treino foi limitado a 10 épocas. Na execução anterior, a melhor época foi a última, o que indica que a acurácia ainda estava subindo. Na execução atual, a melhor época foi a 7, então o número de épocas afeta o resultado de forma diferente em cada divisão.
- **Tempos de execução.** O Fine-Tuning levou 27,45 min na execução anterior e 7,39 min na atual, com o mesmo script. A causa dessa diferença não foi identificada. Os tempos não devem ser usados como comparação de desempenho.
- **Teste externo.** O relatório `12_teste_externo_cnn.json` está em `outputs/*/01_cnn_scratch/` e foi gerado com a divisão anterior. Ele não foi reexecutado após a revisão do `02`.
- **Duas máquinas.** Os resultados da execução anterior vêm de máquinas diferentes, com builds do PyTorch e configurações de carregamento diferentes. Por isso não atribuem a diferença a um fator específico.
- **Checkpoint versionado.** O repositório contém os pesos da execução atual no Windows. Os pesos da execução do Linux não estão versionados, então os relatórios dela podem ser consultados, mas o modelo não pode ser carregado a partir dessa pasta.
- **Redimensionamento sem proporção.** Imagens com proporções muito diferentes de `1:1` são esticadas para `128x128`, o que pode afetar a predição.
- **Publicação pública.** O GitHub Pages publica a pasta inteira do projeto, incluindo `outputs/`, `relatorios/` e o arquivo `.pth`.