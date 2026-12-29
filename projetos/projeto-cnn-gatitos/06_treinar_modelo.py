import importlib
import json
from pathlib import Path
import platform
import random
import sys
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ancora a pasta do projeto para imports e saídas independentes do cwd
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# carrega dinamicamente os módulos locais com nomes numéricos
carregamento_module = importlib.import_module("04_carregamento_dataset")
obter_dataloaders = carregamento_module.obter_dataloaders

modelo_module = importlib.import_module("05_modelo_cnn")
CNNClassificadorGatos = modelo_module.CNNClassificadorGatos

# configura o dispositivo de processamento
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def definir_seed(seed: int = 42):
    # garante reprodutibilidade
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def treinar_uma_epoca(modelo, loader, criterio, otimizador):
    modelo.train()

    perda_acumulada = 0.0
    acertos = 0
    total = 0

    for imagens, rotulos in loader:
        imagens = imagens.to(device)
        rotulos = rotulos.to(device)

        otimizador.zero_grad()

        saidas = modelo(imagens)
        perda = criterio(saidas, rotulos)

        perda.backward()
        otimizador.step()

        perda_acumulada += perda.item() * imagens.size(0)
        _, predicoes = torch.max(saidas, 1)
        acertos += (predicoes == rotulos).sum().item()
        total += rotulos.size(0)

    perda_media = perda_acumulada / total
    acuracia = (acertos / total) * 100

    return perda_media, acuracia

def validar_uma_epoca(modelo, loader, criterio):
    modelo.eval()

    perda_acumulada = 0.0
    acertos = 0
    total = 0

    with torch.inference_mode():
        for imagens, rotulos in loader:
            imagens = imagens.to(device)
            rotulos = rotulos.to(device)

            saidas = modelo(imagens)
            perda = criterio(saidas, rotulos)

            perda_acumulada += perda.item() * imagens.size(0)
            _, predicoes = torch.max(saidas, 1)
            acertos += (predicoes == rotulos).sum().item()
            total += rotulos.size(0)

    perda_media = perda_acumulada / total
    acuracia = (acertos / total) * 100

    return perda_media, acuracia

def plotar_curvas(historico, caminho_salvar):
    epocas = range(1, len(historico["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # curva de perda
    ax1.plot(epocas, historico["train_loss"], label="Treino", marker="o")
    ax1.plot(epocas, historico["val_loss"], label="Validação", marker="s")
    ax1.set_title("Perda (Cross-Entropy) por Época")
    ax1.set_xlabel("Épocas")
    ax1.set_ylabel("Perda")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.6)

    # curva de acurácia
    ax2.plot(epocas, historico["train_acc"], label="Treino", marker="o")
    ax2.plot(epocas, historico["val_acc"], label="Validação", marker="s")
    ax2.set_title("Acurácia (%) por Época")
    ax2.set_xlabel("Épocas")
    ax2.set_ylabel("Acurácia (%)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(caminho_salvar, dpi=300)
    plt.close(fig)

    print(f"  --> curvas de aprendizado salvas em: {caminho_salvar}")

def treinar_modelo(epocas: int = 20, learning_rate: float = 0.001, batch_size: int = 32, paciencia: int = 3):
    definir_seed(42)

    # detecta dinamicamente o sistema operacional e define caminhos organizados
    sistema_atual = platform.system().lower()
    pasta_outputs = BASE_DIR / "outputs" / sistema_atual / "01_cnn_scratch" / "runs" / "run_001"
    pasta_outputs.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 55)
    print("           TREINAMENTO DO MODELO CNN")
    print("=" * 55)

    print(f"\nDispositivo computacional: {device}")
    print(f"Ambiente operacional: {sistema_atual.upper()}")
    print(f"Diretório de saídas: {pasta_outputs.resolve()}")

    # carregando dados
    print("\n[1/4] CARREGANDO DATASETS")
    train_loader, valid_loader, _, classes = obter_dataloaders(tamanho_lote=batch_size)
    print(f"  --> {len(classes)} classes carregadas: {classes}")
    print(f"  --> batches de treino: {len(train_loader)} | batches de validação: {len(valid_loader)}")

    # inicializando modelo, critério e otimizador
    print("\n[2/4] INICIALIZANDO ARQUITETURA E OTIMIZADOR")
    modelo = CNNClassificadorGatos(num_classes=len(classes)).to(device)
    criterio = nn.CrossEntropyLoss()
    otimizador = optim.Adam(modelo.parameters(), lr=learning_rate, weight_decay=1e-4)

    # agendador de learning rate e controle de early stopping
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        otimizador,
        mode="min",
        factor=0.5,
        patience=2
    )

    melhor_perda_val = float("inf")
    melhor_acuracia_val = 0.0
    melhor_epoca = 0
    epocas_sem_melhora = 0
    caminho_melhor_modelo = pasta_outputs / "melhor_modelo.pt"

    historico = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    # 3. loop de treinamento
    print("\n[3/4] INICIANDO LOOP DE TREINAMENTO")
    print("-" * 55)

    inicio_treino = time.time()
    epocas_executadas = 0

    for epoca in range(1, epocas + 1):
        epocas_executadas = epoca
        inicio_epoca = time.time()

        perda_treino, acc_treino = treinar_uma_epoca(modelo, train_loader, criterio, otimizador)
        perda_val, acc_val = validar_uma_epoca(modelo, valid_loader, criterio)

        duracao_epoca = time.time() - inicio_epoca

        historico["train_loss"].append(perda_treino)
        historico["train_acc"].append(acc_treino)
        historico["val_loss"].append(perda_val)
        historico["val_acc"].append(acc_val)

        # atualiza o scheduler com base na perda de validação
        scheduler.step(perda_val)
        lr_atual = otimizador.param_groups[0]["lr"]

        print(
            f"Época [{epoca:02d}/{epocas:02d}] ({duracao_epoca:.1f}s) | "
            f"Treino Loss: {perda_treino:.4f} Acc: {acc_treino:.2f}% | "
            f"Val Loss: {perda_val:.4f} Acc: {acc_val:.2f}% | "
            f"LR: {lr_atual:.6f}"
        )

        # salva o melhor modelo baseado na menor perda de validação
        if perda_val < melhor_perda_val:
            melhor_perda_val = perda_val
            melhor_acuracia_val = acc_val
            melhor_epoca = epoca
            epocas_sem_melhora = 0
            torch.save(modelo.state_dict(), caminho_melhor_modelo)
            print(f"  --> [CHECKPOINT] novo melhor modelo salvo! (Val Loss: {perda_val:.4f})")
        else:
            epocas_sem_melhora += 1
            print(f"  --> sem melhora na Val Loss ({epocas_sem_melhora}/{paciencia})")

        if epocas_sem_melhora >= paciencia:
            print(f"\n[EARLY STOPPING] treinamento interrompido na época {epoca} por ausência de melhora.")
            break

    tempo_total_treino = time.time() - inicio_treino
    tempo_medio_epoca = tempo_total_treino / epocas_executadas if epocas_executadas > 0 else 0.0

    # 4. salvando resultados e gráficos
    print("\n[4/4] SALVANDO HISTÓRICO, MÉTRICAS DE TEMPO E GRÁFICOS")

    torch.save(historico, pasta_outputs / "historico_treino.pt")
    print(f"  --> histórico salvo em: {pasta_outputs / 'historico_treino.pt'}")

    relatorio_tempo = {
        "tempo_total_segundos": round(tempo_total_treino, 2),
        "tempo_total_minutos": round(tempo_total_treino / 60, 2),
        "tempo_medio_por_epoca_segundos": round(tempo_medio_epoca, 2),
        "epocas_executadas": epocas_executadas,
        "melhor_epoca": melhor_epoca,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "melhor_acuracia_validacao_pct": round(melhor_acuracia_val, 2)
    }

    caminho_tempo_json = pasta_outputs / "06_tempo_treino.json"
    with open(caminho_tempo_json, "w", encoding="utf-8") as arquivo:
        json.dump(relatorio_tempo, arquivo, indent=4, ensure_ascii=False)
    print(f"  --> métricas de tempo salvas em: {caminho_tempo_json}")

    plotar_curvas(historico, pasta_outputs / "06_curvas_treinamento.png")

    print("\n" + "=" * 55)
    print("           TREINAMENTO CONCLUÍDO")
    print("=" * 55)
    print(f"  - melhor perda de validação: {melhor_perda_val:.4f}")
    print(f"  - melhor acurácia de validação: {melhor_acuracia_val:.2f}% (época {melhor_epoca})")
    print(f"  - tempo total: {tempo_total_treino:.2f}s ({tempo_total_treino/60:.2f} min)")
    print(f"  - tempo médio por época: {tempo_medio_epoca:.2f}s")
    print(f"  - melhor modelo salvo em: {caminho_melhor_modelo}")
    print("\n  --> todos os processos foram finalizados.\n")

if __name__ == "__main__":
    treinar_modelo(epocas=20, learning_rate=0.001, batch_size=32, paciencia=3)