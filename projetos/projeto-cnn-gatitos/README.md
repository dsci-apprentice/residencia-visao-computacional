# Classificação de Felinos Silvestres — Pipeline Experimental e Inferência (PyTorch)

Projeto de **Pesquisa & Desenvolvimento (P&D) em Visão Computacional e Deep Learning**, voltado à classificação multiclasse de **10 espécies de felinos silvestres** (*Cats in the Wild*).

O projeto contempla um pipeline experimental de ponta a ponta, abrangendo exploração e preparação de dados, desenvolvimento de arquiteturas, Transfer Learning, Fine-Tuning, avaliação quantitativa, monitoramento de hardware e análise comparativa de execução entre **Windows e Linux**.

A solução também disponibiliza uma bancada interativa de inferência, permitindo testar imagens externas utilizando o modelo selecionado, além de relatórios técnicos acessíveis diretamente pelo navegador.

## 1. Experimentação e Seleção do Modelo

A investigação contemplou três estratégias progressivas de modelagem, utilizando imagens redimensionadas para `128x128`, três canais de cor (`RGB`) e normalização baseada nas estatísticas do ImageNet.

| Estratégia | Abordagem | Implementação |
|---|---|---|
| CNN Customizada | Treinamento do zero (*Baseline*) | `05_modelo_cnn.py` |
| MobileNetV2 | Transfer Learning com extrator congelado | `09_transfer_learning_mobilenet.py` |
| MobileNetV2 | Fine-Tuning das camadas selecionadas | `10_fine_tuning_mobilenet.py` |

### Modelo selecionado

A estratégia **MobileNetV2 com Fine-Tuning** foi selecionada como modelo de referência para a etapa de inferência, alcançando **94,96% de acurácia no experimento realizado em ambiente Windows**.

A seleção considera os resultados obtidos durante a experimentação, servindo como referência para a disponibilização da aplicação interativa.

## 2. Relatórios Técnicos e Resultados Experimentais

Os resultados da pesquisa estão organizados em relatórios HTML e artefatos visuais, contemplando:

- Comparação quantitativa entre as estratégias de modelagem.
- Matrizes de confusão e métricas de classificação.
- Curvas de aprendizado e acompanhamento do treinamento.
- Avaliação de desempenho por classe.
- Diagnósticos e monitoramento de hardware.
- Benchmark comparativo entre ambientes Windows e Linux.

**[Acessar Portal Consolidado de Resultados — GitHub Pages](https://dsci-apprentice.github.io/residencia-visao-computacional/)**

Os relatórios são disponibilizados para consulta diretamente pelo navegador, sem necessidade de download.

## 3. Arquitetura e Organização do Repositório

```text
projeto-cnn-gatitos/
├── 01_explorar_dataset.py             # Inspeção do dataset e caracterização visual
├── 02_redividir_dados.py              # Particionamento estratificado (train / val / test)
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
├── outputs/                           # Checkpoints, gráficos e resultados experimentais
├── relatorios/                        # Relatórios técnicos em HTML e JSON
└── requirements.txt                   # Dependências do ambiente
```

## 4. Ambiente Computacional e Reprodutibilidade

O projeto foi desenvolvido e validado com **Python 3.12**, contemplando execução em CPU e GPU, conforme a disponibilidade de hardware e as configurações de cada experimento.

Execute os comandos a seguir **dentro da pasta do projeto** (`projetos/projeto-cnn-gatitos`).

### Windows (PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux (Bash)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

A separação dos experimentos e o registro de informações de hardware permitem acompanhar as condições de execução e analisar diferenças de desempenho entre os sistemas operacionais.

## 5. Bancada Interativa de Inferência — Streamlit

A aplicação `app_streamlit.py` disponibiliza uma interface para experimentação prática com imagens, utilizando exclusivamente o modelo **MobileNetV2 Fine-Tuning** selecionado na etapa experimental.

A inferência é realizada em **CPU**, permitindo executar a aplicação sem depender de GPU.

### Funcionalidades da aplicação

- **Upload de imagens:** envio de imagens pelo navegador para classificação.
- **Visualização da entrada:** exibição da imagem submetida à inferência.
- **Classificação multiclasse:** predição entre as dez espécies contempladas no treinamento.
- **Confiança Top-1:** apresentação da probabilidade associada à classe prevista.
- **Margem Top-1 vs. Top-2:** diferença entre as pontuações das duas classes mais prováveis.
- **Ranking Top-3:** apresentação das três principais hipóteses de classificação.
- **Distribuição de probabilidades:** visualização das pontuações atribuídas às dez classes.
- **Referência experimental:** apresentação da acurácia obtida pelo modelo durante sua avaliação.

### Classes contempladas

1. AFRICAN LEOPARD
2. CARACAL
3. CHEETAH
4. CLOUDED LEOPARD
5. JAGUAR
6. LIONS
7. OCELOT
8. PUMA
9. SNOW LEOPARD
10. TIGER

### Acesso à aplicação online

A bancada de inferência está hospedada no Streamlit Community Cloud e pode ser acessada diretamente pelo navegador, sem necessidade de configuração do ambiente local.

**[Acessar Aplicação de Classificação de Felinos](https://felinos-mobilenet-ft.streamlit.app/)**

### Execução local

Com o ambiente virtual ativado, a partir da pasta do projeto (`projetos/projeto-cnn-gatitos`):

```bash
streamlit run app_streamlit.py
```

O Streamlit disponibilizará a interface localmente para acesso pelo navegador.

## 6. Escopo e Contribuições do Projeto

O projeto integra experimentação científica, avaliação de modelos e disponibilização de uma solução funcional de inferência.

As principais contribuições estão organizadas em três dimensões:

- **Experimental:** investigação de estratégias de aprendizagem profunda e comparação quantitativa dos resultados obtidos.
- **Computacional:** análise das condições de execução, monitoramento de hardware e benchmark entre diferentes sistemas operacionais.
- **Aplicada:** disponibilização dos resultados experimentais e desenvolvimento de uma interface interativa para classificação de imagens.

O resultado é um pipeline experimental de Visão Computacional, acompanhado de documentação técnica, relatórios comparativos e uma aplicação demonstrativa baseada no modelo selecionado.