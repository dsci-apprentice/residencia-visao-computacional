import json
from pathlib import Path
import platform
import matplotlib.pyplot as plt
import numpy as np

def consolidar_comparacao():
    # define diretórios conforme o sistema operacional
    sistema_atual = platform.system().lower()
    pasta_outputs = Path(f"outputs/{sistema_atual}")
    pasta_relatorios = Path(f"relatorios/{sistema_atual}")
    pasta_relatorios.mkdir(parents=True, exist_ok=True)

    pasta_comparativos = Path(f"relatorios/{sistema_atual}/comparativos")
    pasta_comparativos.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 55)
    print(f"   CONSOLIDAÇÃO E COMPARAÇÃO DINÂMICA DE MODELOS ({sistema_atual.upper()})")
    print("=" * 55)

    # define os caminhos dos relatórios individuais
    caminhos_relatorios = {
        "CNN From Scratch": pasta_outputs / "01_cnn_scratch/runs/run_001/06_tempo_treino.json",
        "Transfer Learning": pasta_outputs / "02_transfer_learning/runs/run_001/09_relatorio_transfer_learning.json",
        "Fine-Tuning": pasta_outputs / "03_fine_tuning/runs/run_001/10_relatorio_fine_tuning.json"
    }

    print("\n[1/3] LENDO DINAMICAMENTE OS RELATÓRIOS INDIVIDUAIS")

    dados_modelos = {}
    abordagens = []
    acuracias = []
    tempos = []

    for nome_modelo, caminho in caminhos_relatorios.items():
        if caminho.exists():
            with open(caminho, "r", encoding="utf-8") as f:
                conteudo = json.load(f)
                dados_modelos[nome_modelo] = conteudo

                # extrai métricas dos relatórios
                acc = conteudo.get("melhor_acuracia_validacao_pct", conteudo.get("acuracia", 0.0))
                tempo_min = conteudo.get("tempo_total_minutos", 0.0)

                abordagens.append(nome_modelo)
                acuracias.append(acc)
                tempos.append(tempo_min)
                print(f"  [OK] Carregado: {nome_modelo} -> Acurácia: {acc}% | Tempo: {tempo_min} min")
        else:
            print(f"  [AVISO] Relatório não encontrado para {nome_modelo} em: {caminho}")

    # organiza os resultados consolidados
    relatorio_geral = {
        "ambiente": sistema_atual,
        "resultados_por_abordagem": dados_modelos,
        "status": "consolidação dinâmica executada com sucesso"
    }

    caminho_relatorio_geral = pasta_comparativos / "11_relatorio_comparativo_geral.json"
    with open(caminho_relatorio_geral, "w", encoding="utf-8") as f:
        json.dump(relatorio_geral, f, indent=4, ensure_ascii=False)

    print(f"\n[2/3] GERANDO PAINEL COMPARATIVO COM DADOS REAIS")

    if abordagens:
        fig, ax = plt.subplots(figsize=(10, 6))

        barras = ax.bar(abordagens, acuracias, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
        ax.set_ylabel("Acurácia de Validação (%)", fontsize=10, fontweight="bold")
        ax.set_title(f"Painel Comparativo Geral - Dados Reais ({sistema_atual.upper()})", fontsize=12, fontweight="bold")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", linestyle="--", alpha=0.7)

        # exibe os valores sobre as barras
        for barra in barras:
            altura = barra.get_height()
            ax.annotate(f'{altura:.1f}%',
                        xy=(barra.get_x() + barra.get_width() / 2, altura),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()
        caminho_grafico_final = pasta_comparativos / "11_painel_comparativo_geral.png"
        plt.savefig(caminho_grafico_final, dpi=300)
        plt.close(fig)
        print(f"  --> painel gráfico gerado com dados reais em: {caminho_grafico_final}")
    else:
        print("  [AVISO] Nenhum dado encontrado para plotagem no painel.")

    print("\n[3/3] CONSOLIDAÇÃO CONCLUÍDA")
    print("=" * 55)
    print(f"  - relatório JSON gerado: {caminho_relatorio_geral}")
    print("\n  --> processo de comparação automatizado finalizado.\n")

if __name__ == "__main__":
    consolidar_comparacao()