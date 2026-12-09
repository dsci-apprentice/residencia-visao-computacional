import importlib
import json
from pathlib import Path
import platform
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

# carrega dinamicamente os módulos locais
carregamento_module = importlib.import_module("04_carregamento_dataset")
obter_dataloaders = carregamento_module.obter_dataloaders

modelo_module = importlib.import_module("05_modelo_cnn")
CNNClassificadorGatos = modelo_module.CNNClassificadorGatos

# configura o dispositivo de processamento
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _descrever_confusoes_classe(matriz_abs: np.ndarray, idx_classe: int, classes: list[str]) -> str:
    suporte = int(matriz_abs[idx_classe].sum())
    if suporte <= 0:
        return "Sem amostras no conjunto de teste"

    erros = []
    for col_idx, nome_pred in enumerate(classes):
        if col_idx == idx_classe:
            continue
        qtd = int(matriz_abs[idx_classe, col_idx])
        if qtd > 0:
            pct = (qtd / suporte) * 100.0
            erros.append((qtd, f"{qtd} → {nome_pred} ({pct:.1f}%)"))

    erros.sort(key=lambda item: item[0], reverse=True)
    if erros:
        return ", ".join(desc for _, desc in erros[:2])

    recebidos = [
        (int(matriz_abs[row_idx, idx_classe]), classes[row_idx])
        for row_idx in range(len(classes))
        if row_idx != idx_classe and int(matriz_abs[row_idx, idx_classe]) > 0
    ]
    recebidos.sort(key=lambda item: item[0], reverse=True)
    if recebidos:
        qtd_rec, nome_rec = recebidos[0]
        return f"0 erros próprios (recebeu {qtd_rec} de {nome_rec})"
    return "0 erros registrados"


def salvar_metricas_json(y_real, y_pred, classes, caminho_salvar: Path):
    relatorio = classification_report(
        y_real,
        y_pred,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )
    matriz_abs = confusion_matrix(y_real, y_pred, labels=list(range(len(classes))))

    especies_dados = []
    for idx, cl in enumerate(classes):
        dados_cl = relatorio.get(cl, {})
        suporte = int(dados_cl.get("support", int(matriz_abs[idx].sum())))
        acertos = int(matriz_abs[idx, idx]) if matriz_abs.size > 0 else 0
        precisao = round(float(dados_cl.get("precision", 0.0)) * 100.0, 2)
        recall = round(float(dados_cl.get("recall", 0.0)) * 100.0, 2)
        f1 = round(float(dados_cl.get("f1-score", 0.0)) * 100.0, 2)
        confusao = _descrever_confusoes_classe(matriz_abs, idx, classes)

        especies_dados.append({
            "especie": cl,
            "suporte": suporte,
            "acertos": acertos,
            "precisao": precisao,
            "recall": recall,
            "f1": f1,
            "confusao": confusao
        })

    total_imagens = int(len(y_real))
    total_acertos = int(np.trace(matriz_abs)) if matriz_abs.size > 0 else 0
    acuracia_global = round((total_acertos / total_imagens) * 100.0, 2) if total_imagens > 0 else 0.0

    payload = {
        "total_imagens": total_imagens,
        "total_acertos": total_acertos,
        "acuracia_teste_pct": acuracia_global,
        "macro_avg": {
            "precisao": round(float(relatorio.get("macro avg", {}).get("precision", 0.0)) * 100.0, 2),
            "recall": round(float(relatorio.get("macro avg", {}).get("recall", 0.0)) * 100.0, 2),
            "f1": round(float(relatorio.get("macro avg", {}).get("f1-score", 0.0)) * 100.0, 2)
        },
        "weighted_avg": {
            "precisao": round(float(relatorio.get("weighted avg", {}).get("precision", 0.0)) * 100.0, 2),
            "recall": round(float(relatorio.get("weighted avg", {}).get("recall", 0.0)) * 100.0, 2),
            "f1": round(float(relatorio.get("weighted avg", {}).get("f1-score", 0.0)) * 100.0, 2)
        },
        "especies": especies_dados
    }

    with open(caminho_salvar, "w", encoding="utf-8") as arquivo:
        json.dump(payload, arquivo, indent=4, ensure_ascii=False)

    print(f"  --> métricas por classe salvas em JSON em: {caminho_salvar}")


def plotar_matrizes_confusao(y_real, y_pred, classes, caminho_salvar):
    # calcula as matrizes de confusão
    matriz_abs = confusion_matrix(y_real, y_pred)
    matriz_norm = (
        matriz_abs.astype("float")
        / matriz_abs.sum(axis=1)[:, np.newaxis]
        * 100
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

    # gera a matriz de confusão absoluta
    sns.heatmap(
        matriz_abs,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax1,
        cbar=False
    )

    ax1.set_title(
        "Matriz de Confusão (Valores Absolutos)",
        fontsize=12,
        fontweight="bold",
        pad=12
    )
    ax1.set_xlabel(
        "Classe Predita pelo Modelo",
        fontsize=10,
        fontweight="bold",
        labelpad=10
    )
    ax1.set_ylabel(
        "Classe Real (Gabarito)",
        fontsize=10,
        fontweight="bold"
    )
    ax1.set_xticklabels(
        classes,
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=9.5
    )
    ax1.set_yticklabels(classes, rotation=0, fontsize=9.5)

    # gera a matriz de confusão normalizada
    sns.heatmap(
        matriz_norm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax2,
        cbar=True
    )

    ax2.set_title(
        "Matriz de Confusão Normalizada (Recall %)",
        fontsize=12,
        fontweight="bold",
        pad=12
    )
    ax2.set_xlabel(
        "Classe Predita pelo Modelo",
        fontsize=10,
        fontweight="bold",
        labelpad=10
    )
    ax2.set_ylabel(
        "Classe Real (Gabarito)",
        fontsize=10,
        fontweight="bold"
    )
    ax2.set_xticklabels(
        classes,
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=9.5
    )
    ax2.set_yticklabels(classes, rotation=0, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(caminho_salvar, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"  --> matrizes de confusão salvas em: {caminho_salvar}")


def plotar_metricas_por_classe(y_real, y_pred, classes, caminho_salvar):
    # calcula as métricas individuais
    relatorio = classification_report(
        y_real,
        y_pred,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    # extrai as métricas de cada classe
    precision = [relatorio[cl]["precision"] * 100 for cl in classes]
    recall = [relatorio[cl]["recall"] * 100 for cl in classes]
    f1 = [relatorio[cl]["f1-score"] * 100 for cl in classes]

    y_pos = np.arange(len(classes))
    largura = 0.25

    fig, ax = plt.subplots(figsize=(13, max(7.2, len(classes) * 0.78)), facecolor="#FFFFFF")
    ax.set_facecolor("#FAFBFC")

    # apresenta as métricas em barras horizontais com paleta sóbria técnica
    barras_prec = ax.barh(
        y_pos - largura,
        precision,
        largura,
        label="Precisão (%)",
        color="#2E6B9E",
        edgecolor="none"
    )
    barras_rec = ax.barh(
        y_pos,
        recall,
        largura,
        label="Recall (%)",
        color="#6798C2",
        edgecolor="none"
    )
    barras_f1 = ax.barh(
        y_pos + largura,
        f1,
        largura,
        label="F1-Score (%)",
        color="#162E4D",
        edgecolor="none"
    )

    for grupo_barras in (barras_prec, barras_rec, barras_f1):
        ax.bar_label(grupo_barras, fmt="%.1f%%", padding=4, fontsize=8, color="#1F2937")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(classes, fontweight="bold", fontsize=9.5, color="#111827")
    ax.invert_yaxis()
    ax.set_xlabel("Desempenho (%)", fontsize=10, fontweight="bold", color="#1F2937", labelpad=8)
    ax.set_title(
        "Desempenho Detalhado por Espécie no Conjunto de Teste",
        loc="left",
        fontsize=12.5,
        fontweight="bold",
        color="#162E4D",
        pad=14
    )
    ax.set_xlim(0, 114)
    ax.tick_params(axis="x", colors="#374151", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
        fontsize=8.8
    )
    ax.grid(axis="x", linestyle="--", linewidth=0.7, color="#CBD5E1", alpha=0.8)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(caminho_salvar, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"  --> gráfico de métricas por classe salvo em: {caminho_salvar}")


def plotar_grafico_erro(caminho_historico: Path, caminho_salvar: Path):
    """Gera o gráfico de taxa de erro do treinamento."""

    if not caminho_historico.exists():
        print(
            f"  [AVISO] histórico não encontrado: {caminho_historico}"
        )
        print("  --> gráfico de erro não gerado.")
        return

    # carrega o histórico de treinamento
    historico = torch.load(
        caminho_historico,
        map_location="cpu",
        weights_only=True
    )

    epocas = range(1, len(historico["train_acc"]) + 1)

    # calcula as taxas de erro
    taxa_erro_treino = [
        100 - acc for acc in historico["train_acc"]
    ]
    taxa_erro_val = [
        100 - acc for acc in historico["val_acc"]
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )

    # apresenta a evolução das taxas de erro
    ax.plot(
        epocas,
        taxa_erro_treino,
        label="Taxa de Erro - Treino (%)",
        color="#d62728",
        linewidth=2
    )
    ax.plot(
        epocas,
        taxa_erro_val,
        label="Taxa de Erro - Validação (%)",
        color="#9467bd",
        linewidth=2,
        linestyle="--"
    )

    ax.set_title(
        "Evolução da Taxa de Erro (%) por Época",
        fontsize=12,
        fontweight="bold"
    )
    ax.set_xlabel("Épocas", fontsize=10)
    ax.set_ylabel("Taxa de Erro (%)", fontsize=10)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.7)

    plt.tight_layout()
    plt.savefig(caminho_salvar, dpi=300)
    plt.close(fig)

    print(f"  --> gráfico de taxa de erro salvo em: {caminho_salvar}")


def avaliar_modelo():
    # detecta dinamicamente o sistema operacional e define os caminhos organizados
    sistema_atual = platform.system().lower()
    pasta_outputs = Path(f"outputs/{sistema_atual}/01_cnn_scratch/runs/run_001")
    pasta_outputs.mkdir(parents=True, exist_ok=True)

    caminho_modelo = pasta_outputs / "melhor_modelo.pt"
    caminho_historico = pasta_outputs / "historico_treino.pt"

    print("\n" + "=" * 55)
    print("           AVALIAÇÃO DO MODELO CNN")
    print("=" * 55)

    print(f"\nDispositivo computacional: {device}")
    print(f"Ambiente operacional: {sistema_atual.upper()}")

    # verifica a existência dos pesos treinados
    if not caminho_modelo.exists():
        print(
            f"\n[ERRO] modelo não encontrado: {caminho_modelo}"
        )
        print("Execute primeiro a etapa de treinamento.")
        return

    # carrega os dados e inicializa a arquitetura
    print("\n[1/4] CARREGANDO DADOS E MODELO")

    _, _, test_loader, classes = obter_dataloaders()

    modelo = CNNClassificadorGatos(
        num_classes=len(classes)
    ).to(device)

    modelo.load_state_dict(
        torch.load(
            caminho_modelo,
            map_location=device,
            weights_only=True
        )
    )

    modelo.eval()

    print(f"  --> classes identificadas: {len(classes)}")
    print(f"  --> pesos carregados: {caminho_modelo}")

    # executa a inferência no conjunto de teste
    print("\n[2/4] EXECUTANDO INFERÊNCIA")

    todas_predicoes = []
    todos_rotulos_reais = []

    with torch.inference_mode():
        for imagens, rotulos in test_loader:
            imagens = imagens.to(device)
            rotulos = rotulos.to(device)

            saidas = modelo(imagens)
            _, predicoes = torch.max(saidas, 1)

            todas_predicoes.extend(
                predicoes.cpu().numpy()
            )
            todos_rotulos_reais.extend(
                rotulos.cpu().numpy()
            )

    total_imagens = len(todos_rotulos_reais)

    print(f"  --> imagens avaliadas: {total_imagens}")

    # gera o relatório de classificação
    print("\n[3/4] RELATÓRIO DE CLASSIFICAÇÃO")
    print("-" * 55)

    relatorio = classification_report(
        todos_rotulos_reais,
        todas_predicoes,
        target_names=classes,
        zero_division=0
    )

    print(relatorio)

    salvar_metricas_json(
        todos_rotulos_reais,
        todas_predicoes,
        classes,
        pasta_outputs / "07_metricas_por_classe.json"
    )

    # gera as visualizações das métricas
    print("\n[4/4] GERANDO VISUALIZAÇÕES")

    plotar_matrizes_confusao(
        todos_rotulos_reais,
        todas_predicoes,
        classes,
        pasta_outputs / "07_matrizes_confusao.png"
    )

    plotar_metricas_por_classe(
        todos_rotulos_reais,
        todas_predicoes,
        classes,
        pasta_outputs / "07_metricas_por_classe.png"
    )

    plotar_grafico_erro(
        caminho_historico,
        pasta_outputs / "07_grafico_taxa_erro.png"
    )

    # finaliza a avaliação
    print("\n" + "=" * 55)
    print("           AVALIAÇÃO CONCLUÍDA")
    print("=" * 55)

    print(f"  - imagens avaliadas: {total_imagens}")
    print(f"  - classes identificadas: {len(classes)}")
    print(f"  - dispositivo utilizado: {device}")
    print(f"  - diretório de resultados: {pasta_outputs.resolve()}")

    print("\n  --> todos os processos foram finalizados.\n")


if __name__ == "__main__":
    avaliar_modelo()