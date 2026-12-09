import copy
import json
import random
import sys
import time
from pathlib import Path
import platform
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

def definir_seed(seed: int = 42):
    # garante reprodutibilidade
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def plotar_curvas_aprendizado(historico, melhor_epoca, caminho_salvar):
    # gera as curvas de loss e acurácia do Transfer Learning
    epocas = range(1, len(historico["train_loss"]) + 1)

    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # apresenta a evolução da perda
    ax1.plot(
        epocas,
        historico["train_loss"],
        label="Treino Loss",
        color="#1f77b4",
        linewidth=2
    )

    ax1.plot(
        epocas,
        historico["val_loss"],
        label="Validação Loss",
        color="#ff7f0e",
        linewidth=2
    )

    ax1.axvline(
        x=melhor_epoca,
        color="red",
        linestyle="--",
        alpha=0.7,
        label=f"Melhor época ({melhor_epoca})"
    )

    ax1.set_title(
        "MobileNetV2 (TL) - Evolução da Perda",
        fontsize=12,
        fontweight="bold"
    )
    ax1.set_xlabel("Épocas", fontsize=10)
    ax1.set_ylabel("Perda (Loss)", fontsize=10)
    ax1.legend(loc="upper right")

    # apresenta a evolução da acurácia
    ax2.plot(
        epocas,
        historico["train_acc"],
        label="Treino Acc (%)",
        color="#1f77b4",
        linewidth=2
    )

    ax2.plot(
        epocas,
        historico["val_acc"],
        label="Validação Acc (%)",
        color="#ff7f0e",
        linewidth=2
    )

    ax2.axvline(
        x=melhor_epoca,
        color="red",
        linestyle="--",
        alpha=0.7,
        label=f"Melhor época ({melhor_epoca})"
    )

    ax2.set_title(
        "MobileNetV2 (TL) - Evolução da Acurácia (%)",
        fontsize=12,
        fontweight="bold"
    )
    ax2.set_xlabel("Épocas", fontsize=10)
    ax2.set_ylabel("Acurácia (%)", fontsize=10)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(caminho_salvar, dpi=300)
    plt.close(fig)

    print(f"  --> gráfico de curvas salvo em: {caminho_salvar}")

def executar_transfer_learning():
    # inicializa a reprodutibilidade experimental
    definir_seed(42)

    # seleciona o dispositivo disponível
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # define os hiperparâmetros
    batch_size = 32
    epochs = 10
    learning_rate = 1e-3
    num_classes = 10

    num_workers = 0 if sys.platform.startswith("win") else 2

    # detecta dinamicamente o sistema operacional e direciona a pasta de outputs
    sistema_atual = platform.system().lower()
    pasta_outputs = Path(f"outputs/{sistema_atual}/02_transfer_learning/runs/run_001")
    pasta_outputs.mkdir(parents=True, exist_ok=True)

    print("\n=== TRANSFER LEARNING MOBILENETV2 ===")
    print("-" * 55)

    print(f"dispositivo detectado: {device}")
    print(f"ambiente operacional: {sistema_atual.upper()}")

    print(
        f"parâmetros: épocas máx={epochs} | "
        f"batch_size={batch_size} | "
        f"lr={learning_rate} | "
        f"num_classes={num_classes}\n"
    )

    # define as transformações dos dados
    data_transforms = {
        "train": transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ]),
        "val": transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])
    }

    data_dir = Path("dados_reorganizados")

    if not data_dir.exists():
        print(f"\nerro: diretório '{data_dir}' não encontrado.")
        return

    data_subdirs = {
        "train": "train",
        "val": "valid"
    }

    # carrega os conjuntos de treino e validação
    image_datasets = {
        fase: datasets.ImageFolder(
            data_dir / data_subdirs[fase],
            data_transforms[fase]
        )
        for fase in ["train", "val"]
    }

    dataloaders = {
        fase: DataLoader(
            image_datasets[fase],
            batch_size=batch_size,
            shuffle=(fase == "train"),
            num_workers=num_workers,
            pin_memory=(device.type == "cuda")
        )
        for fase in ["train", "val"]
    }

    dataset_sizes = {
        fase: len(image_datasets[fase])
        for fase in ["train", "val"]
    }

    # verifica a compatibilidade das classes
    classes = image_datasets["train"].classes

    if classes != image_datasets["val"].classes:
        raise ValueError(
            "treino e validação possuem classes diferentes."
        )

    num_classes = len(classes)

    print(f"classes identificadas: {classes}")
    print(
        f"imagens: treino={dataset_sizes['train']} | "
        f"validação={dataset_sizes['val']}"
    )

    # carrega a MobileNetV2 pré-treinada
    weights = models.MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)

    # congela o extrator de características
    for param in model.parameters():
        param.requires_grad = False

    # adapta a classificação às classes do projeto
    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes)
    )

    model = model.to(device)

    # configura a função de perda e o otimizador
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.classifier.parameters(),
        lr=learning_rate
    )

    # inicializa os controles do treinamento
    inicio_treino = time.time()

    best_model_weights = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    melhor_epoca = 0

    historico = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    epoca_finalizada = 0

    # executa o treinamento por épocas
    for epoch in range(epochs):
        epoca_finalizada = epoch

        perda_epoca = {}
        acuracia_epoca = {}

        print(f"\népoca [{epoch + 1}/{epochs}]")
        print("-" * 55)

        # executa as etapas de treino e validação
        for fase in ["train", "val"]:
            model.train() if fase == "train" else model.eval()

            running_loss = 0.0
            running_corrects = 0

            # processa os lotes da etapa atual
            for inputs, labels in dataloaders[fase]:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad()

                with torch.set_grad_enabled(fase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if fase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(
                    preds == labels
                ).item()

            # calcula as métricas da etapa
            epoch_loss = running_loss / dataset_sizes[fase]
            epoch_acc = (
                running_corrects / dataset_sizes[fase]
            ) * 100

            perda_epoca[fase] = epoch_loss
            acuracia_epoca[fase] = epoch_acc

            historico[f"{fase}_loss"].append(epoch_loss)
            historico[f"{fase}_acc"].append(epoch_acc)

            print(
                f"  - {fase.upper():<5} | "
                f"loss: {epoch_loss:.4f} | "
                f"acc: {epoch_acc:.2f}%"
            )

        # atualiza o melhor checkpoint
        if acuracia_epoca["val"] > best_acc:
            best_acc = acuracia_epoca["val"]
            melhor_epoca = epoch + 1

            best_model_weights = copy.deepcopy(
                model.state_dict()
            )

            print(
                f"  --> melhor modelo salvo "
                f"(val acc: {best_acc:.2f}%)"
            )

        else:
            print("  --> sem melhoria na validação")

    # calcula o tempo total e médio
    tempo_total = time.time() - inicio_treino
    total_epocas = epoca_finalizada + 1

    tempo_medio = (
        tempo_total / total_epocas
        if total_epocas > 0
        else 0
    )

    print("\n=== MÉTRICAS DE TREINAMENTO ===")
    print("-" * 55)

    print(
        f"  - tempo total: "
        f"{tempo_total / 60:.2f} minutos "
        f"({tempo_total:.2f}s)"
    )

    print(f"  - tempo médio por época: {tempo_medio:.2f}s")
    print(f"  - melhor acurácia: {best_acc:.2f}%")
    print(f"  - melhor época: {melhor_epoca}/{epochs}")
    print(f"  - total de épocas: {total_epocas}")

    # salva os artefatos do experimento
    output_path = (
        pasta_outputs / "mobilenet_transfer_learning.pth"
    )

    torch.save(best_model_weights, output_path)

    caminho_historico = (
        pasta_outputs / "historico_transfer_learning.pt"
    )

    torch.save(historico, caminho_historico)

    # gera os gráficos de aprendizado
    caminho_grafico = (
        pasta_outputs / "09_curvas_transfer_learning.png"
    )

    print("\ngerando visualizações...")

    plotar_curvas_aprendizado(
        historico,
        melhor_epoca,
        caminho_grafico
    )

    # organiza o relatório do experimento
    relatorio_tl = {
        "modelo": "MobileNetV2 - Transfer Learning",
        "tempo_total_segundos": round(tempo_total, 2),
        "tempo_total_minutos": round(tempo_total / 60, 2),
        "tempo_medio_por_epoca_segundos": round(tempo_medio, 2),
        "melhor_acuracia_validacao_pct": round(best_acc, 2),
        "melhor_epoca": melhor_epoca,
        "epocas_totais": total_epocas,
        "learning_rate": learning_rate,
        "batch_size": batch_size
    }

    # salva o relatório em json
    caminho_json = (
        pasta_outputs / "09_relatorio_transfer_learning.json"
    )

    with open(caminho_json, "w", encoding="utf-8") as arquivo:
        json.dump(
            relatorio_tl,
            arquivo,
            indent=4,
            ensure_ascii=False
        )

    print("\n=== ARQUIVOS GERADOS ===")
    print("-" * 55)

    print(f"  --> pesos salvos em: {output_path}")
    print(f"  --> histórico salvo em: {caminho_historico}")
    print(f"  --> gráfico salvo em: {caminho_grafico}")
    print(f"  --> relatório salvo em: {caminho_json}")

    print("\n=== TRANSFER LEARNING CONCLUÍDO ===")
    print("-" * 55)

if __name__ == "__main__":
    executar_transfer_learning()