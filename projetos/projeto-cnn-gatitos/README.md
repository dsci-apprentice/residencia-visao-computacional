# Classificação de Felinos Silvestres — Pipeline Experimental e Inferência (PyTorch)

Projeto de **Pesquisa & Desenvolvimento (P&D)** em Visão Computacional e Deep Learning. Classifica imagens em **10 espécies de felinos silvestres** usando o dataset *Cats in the Wild* (Kaggle: `gpiosenka/cats-in-the-wild-image-classification`).

O repositório cobre o pipeline completo: preparação de dados, três estratégias de modelagem, avaliação, monitoramento de hardware, comparação entre Windows e Linux e uma bancada interativa de inferência.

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
6. [Limitações conhecidas](#6-limitações-conhecidas)

## 1. Estrutura do repositório

Todos os caminhos abaixo são relativos à pasta `projetos/projeto-cnn-gatitos/`.

```text
projeto-cnn-gatitos/
├── 01_explorar_dataset.py             # Inspeção do dataset e caracterização visual
├── 02_redividir_dados.py              # Divisão por espécie em train / valid / test
├── 03_data_augmentation.py            # Estratégias de aumento e pré-processamento
├── 04_carregamento_dataset.py         # DataLoaders e pipeline de tensores PyTorch
├── 05_modelo_cnn.py                   # Arquitetura CNN baseline (treinamento do zero)
├── 06_treinar_modelo.py               # Loop de treinamento, checkpoints e tempos
├── 07_avaliar_modelo.py               # Avaliação estatística e métricas por classe
├── 08_monitoramento_hardware.py       # Monitoramento de CPU, GPU, RAM e sistema operacional
├── 09_transfer_learning_mobilenet.py  # MobileNetV2 com camadas congeladas
├── 10_fine_tuning_mobilenet.py        # MobileNetV2 com Fine-Tuning
├── 11_comparacao_modelos.py           # Consolidação comparativa dos três modelos
├── 12_teste_externo_cnn.py            # Avaliação de generalização em conjunto externo
├── app_streamlit.py                   # Bancada interativa de inferência
├── index.html                         # Portal de acesso aos relatórios
├── outputs/                           # Checkpoints, gráficos e métricas por sistema operacional
├── relatorios/                        # Relatórios técnicos em HTML e JSON
├── dados_reorganizados/               # Gerada pelo 02: train/, valid/ e test/ (não versionada)
├── venv/                              # Ambiente virtual local (não versionado)
└── requirements.txt                   # Dependências do ambiente
```

## 2. Ambiente

O projeto foi desenvolvido com **Python 3.12**. Execute os comandos a seguir **dentro da pasta do projeto**.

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

## 3. Modelagem e resultados

### Estratégias

As imagens foram redimensionadas para `128x128`, em três canais (`RGB`), com normalização pelas estatísticas do ImageNet.

| Estratégia | Abordagem | Implementação |
|---|---|---|
| CNN Customizada | Treinamento do zero (*baseline*) | `05_modelo_cnn.py` |
| MobileNetV2 | Transfer Learning com extrator congelado | `09_transfer_learning_mobilenet.py` |
| MobileNetV2 | Fine-Tuning das camadas finais (`features[14:]`) | `10_fine_tuning_mobilenet.py` |

O Fine-Tuning usa Adam, taxa de aprendizado `1e-4`, batch de 32, 10 épocas, espelhamento horizontal no treino e semente `42`.

### Resultados do Fine-Tuning

Os valores vêm do `10_relatorio_fine_tuning.json` de cada ambiente. São métricas de **validação**.

| Ambiente | Acurácia de validação | Melhor época | Tempo total |
|---|---|---|---|
| Windows | 94,96% | 10 / 10 | 27,45 min |
| Linux | 92,44% | 7 / 10 | 19,60 min |

As execuções foram feitas separadamente, então a diferença pode vir do hardware, do ambiente ou de variação entre execuções.

### Modelo de referência

A estratégia **MobileNetV2 com Fine-Tuning** é o modelo usado na aplicação de inferência. Não há, no repositório, uma avaliação em conjunto de teste para esse modelo. Veja a seção 6.

## 4. Como reproduzir

Execute os passos a seguir a partir da pasta do projeto (`projetos/projeto-cnn-gatitos`), com o ambiente da seção 2 ativado. Os scripts usam caminhos relativos à pasta de execução.

**1. Instalar o `kagglehub`.** O script de divisão baixa o dataset por essa biblioteca.

```bash
pip install kagglehub
```

**2. Gerar `dados_reorganizados/`.**

```bash
python 02_redividir_dados.py
```

O script baixa o dataset `gpiosenka/cats-in-the-wild-image-classification` para o cache do kagglehub, o que pode exigir credenciais do Kaggle. Em seguida, reúne as imagens de cada espécie e as divide em 80% para treino, 10% para validação e 10% para teste. As cópias vão para `dados_reorganizados/train/`, `valid/` e `test/`.

Se `dados_reorganizados/` já existir, o script a apaga inteira antes de recriá-la.

**3. Treinar o Fine-Tuning.**

```bash
python 10_fine_tuning_mobilenet.py
```

O treino usa apenas `train/` e `valid/`. Os arquivos de `outputs/<sistema>/03_fine_tuning/runs/run_001/` são sobrescritos a cada execução.

**4. Abrir a aplicação.**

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
- **Pré-processamento:** a imagem é convertida para RGB e redimensionada para `128x128`, sem preservar a proporção original.

## 6. Limitações conhecidas

- **Métricas de validação.** A acurácia reportada para o Fine-Tuning é de validação, usada também para escolher o melhor checkpoint. Não há, no repositório, um relatório de teste para esse modelo.
- **Teste externo só para a CNN do zero.** O relatório `12_relatorio_teste_externo_cnn.json` aparece em `outputs/*/01_cnn_scratch/`.
- **Melhor época no fim do treino.** No Windows, a melhor época foi a 10 de 10, o que indica que o modelo ainda estava melhorando. Mais épocas podem mudar o resultado.
- **Só um checkpoint versionado.** O arquivo de pesos do Linux não está no repositório. Os relatórios dele estão, mas o modelo não pode ser carregado a partir dessa pasta.
- **Divisão dos dados não verificada entre sistemas.** A ordem de leitura dos arquivos pode variar entre sistemas, e o Windows encontra extensões em maiúsculas que o Linux ignora. Ambos podem gerar divisões diferentes, o que afetaria a comparação entre ambientes. Esse ponto ainda não foi verificado.
- **Redimensionamento sem proporção.** Imagens com proporções muito diferentes de `1:1` podem ter predições afetadas.
- **Publicação pública.** O GitHub Pages publica a pasta inteira do projeto. Por isso, `outputs/`, `relatorios/` e o arquivo `.pth` ficam acessíveis publicamente.