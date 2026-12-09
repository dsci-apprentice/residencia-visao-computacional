import copy
import json
import os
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
    # gera as curvas de loss e acurácia do Fine-Tuning
    epocas = range(1, len(historico["train_loss"]) + 1)

    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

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
        "MobileNetV2 (Fine-Tuning) - Evolução da Perda",
        fontsize=12,
        fontweight="bold"
    )
    ax1.set_xlabel("Épocas", fontsize=10)
    ax1.set_ylabel("Perda (Loss)", fontsize=10)
    ax1.legend(loc="upper right")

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
        "MobileNetV2 (Fine-Tuning) - Evolução da Acurácia (%)",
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

def executar_fine_tuning():
    # inicializa a reprodutibilidade experimental
    definir_seed(42)

    # seleciona o dispositivo disponível
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # define os hiperparâmetros
    batch_size = 32
    epochs = 10
    learning_rate = 1e-4
    num_classes = 10

    num_workers = 0 if sys.platform.startswith("win") else 2

    # detecta dinamicamente o sistema operacional e direciona a pasta de outputs
    sistema_atual = platform.system().lower()
    pasta_outputs = Path(f"outputs/{sistema_atual}/03_fine_tuning/runs/run_001")
    pasta_outputs.mkdir(parents=True, exist_ok=True)

    print("\n=== FINE-TUNING MOBILENETV2 ===")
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
        x: datasets.ImageFolder(
            data_dir / data_subdirs[x],
            data_transforms[x]
        )
        for x in ["train", "val"]
    }

    dataloaders = {
        x: DataLoader(
            image_datasets[x],
            batch_size=batch_size,
            shuffle=(x == "train"),
            num_workers=num_workers,
            pin_memory=(device.type == "cuda")
        )
        for x in ["train", "val"]
    }

    dataset_sizes = {
        x: len(image_datasets[x])
        for x in ["train", "val"]
    }

    # verifica a quantidade de classes
    classes = image_datasets["train"].classes

    if len(classes) != num_classes:
        raise ValueError(
            f"quantidade de classes incompatível: "
            f"esperado={num_classes} | encontrado={len(classes)}"
        )

    print(f"classes identificadas: {classes}")
    print(
        f"imagens: treino={dataset_sizes['train']} | "
        f"validação={dataset_sizes['val']}"
    )

    # carrega a MobileNetV2 pré-treinada
    weights = models.MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)

    # adapta a classificação às classes do projeto
    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes)
    )

    # congela as camadas iniciais
    for param in model.features.parameters():
        param.requires_grad = False

    # libera os blocos finais para treinamento
    for param in model.features[14:].parameters():
        param.requires_grad = True

    model = model.to(device)

    # configura a função de perda e o otimizador
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate
    )

    # inicializa os controles do treinamento
    start_time = time.time()
    best_model_weights = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    melhor_epoca = 0

    historico = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    # executa as épocas de treinamento
    for epoch in range(epochs):
        print(f"\népoca [{epoch + 1}/{epochs}]")
        print("-" * 55)

        for phase in ["train", "val"]:
            model.train() if phase == "train" else model.eval()

            running_loss = 0.0
            running_corrects = 0

            # processa os lotes da etapa atual
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            # calcula as métricas da etapa
            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = (
                running_corrects.double() / dataset_sizes[phase]
            ).item() * 100

            historico[f"{phase}_loss"].append(epoch_loss)
            historico[f"{phase}_acc"].append(epoch_acc)

            print(
                f"  - {phase.upper():<5} | "
                f"loss: {epoch_loss:.4f} | "
                f"acc: {epoch_acc:.2f}%"
            )

            # atualiza o melhor checkpoint
            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                melhor_epoca = epoch + 1
                best_model_weights = copy.deepcopy(model.state_dict())

                print(
                    f"  --> melhor modelo salvo "
                    f"(val acc: {best_acc:.2f}%)"
                )

    # calcula o tempo total do experimento
    time_elapsed = time.time() - start_time

    tempo_minutos = time_elapsed / 60

    print("\n=== MÉTRICAS DE TREINAMENTO ===")
    print("-" * 55)

    print(
        f"  - tempo total: "
        f"{tempo_minutos:.2f} minutos "
        f"({time_elapsed:.2f}s)"
    )

    print(f"  - melhor acurácia: {best_acc:.2f}%")
    print(f"  - melhor época: {melhor_epoca}/{epochs}")

    # salva os artefatos do experimento
    output_path = pasta_outputs / "mobilenet_fine_tuning.pth"

    torch.save(best_model_weights, output_path)

    torch.save(
        historico,
        pasta_outputs / "historico_fine_tuning.pt"
    )

    # gera os gráficos de aprendizado
    caminho_grafico = (
        pasta_outputs / "10_curvas_fine_tuning.png"
    )

    print("\ngerando visualizações...")
    plotar_curvas_aprendizado(
        historico,
        melhor_epoca,
        caminho_grafico
    )

    # prepara o relatório do experimento
    relatorio_ft = {
        "modelo": "MobileNetV2 - Fine-Tuning",
        "tempo_total_segundos": round(time_elapsed, 2),
        "tempo_total_minutos": round(tempo_minutos, 2),
        "melhor_acuracia_validacao_pct": round(best_acc, 2),
        "melhor_epoca": melhor_epoca,
        "epocas_totais": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size
    }

    # salva o relatório em json
    caminho_json = (
        pasta_outputs / "10_relatorio_fine_tuning.json"
    )

    with open(caminho_json, "w", encoding="utf-8") as arquivo:
        json.dump(
            relatorio_ft,
            arquivo,
            indent=4,
            ensure_ascii=False
        )

    print("\n=== ARQUIVOS GERADOS ===")
    print("-" * 55)

    print(f"  --> pesos salvos em: {output_path}")
    print(
        f"  --> histórico salvo em: "
        f"{pasta_outputs / 'historico_fine_tuning.pt'}"
    )
    print(f"  --> gráfico salvo em: {caminho_grafico}")
    print(f"  --> relatório salvo em: {caminho_json}")

    print("\n=== FINE-TUNING CONCLUÍDO ===")
    print("-" * 55)

if __name__ == "__main__":
    executar_fine_tuning()