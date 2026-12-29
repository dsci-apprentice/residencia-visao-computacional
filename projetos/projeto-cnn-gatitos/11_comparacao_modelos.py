import json
from pathlib import Path
import platform
import matplotlib.pyplot as plt

# ancora a pasta do projeto para leitura e relatórios independentes do cwd
BASE_DIR = Path(__file__).resolve().parent

def _normalizar_pct(valor: object) -> float:
    if isinstance(valor, (int, float)):
        num = float(valor)
        # normaliza fração (0-1) para percentual quando o relatório vier nessa escala
        return round(num * 100.0, 2) if num <= 1.0 else round(num, 2)
    return 0.0

def consolidar_comparacao() -> None:
    sistema_atual = platform.system().lower()
    pasta_outputs = BASE_DIR / "outputs" / sistema_atual
    pasta_comparativos = BASE_DIR / "relatorios" / sistema_atual / "comparativos"
    pasta_comparativos.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 55)
    print(f"   CONSOLIDAÇÃO E COMPARAÇÃO DINÂMICA DE MODELOS ({sistema_atual.upper()})")
    print("=" * 55)

    caminhos_relatorios = {
        "CNN From Scratch": pasta_outputs / "01_cnn_scratch/runs/run_001/06_tempo_treino.json",
        "Transfer Learning": pasta_outputs / "02_transfer_learning/runs/run_001/09_relatorio_transfer_learning.json",
        "Fine-Tuning": pasta_outputs / "03_fine_tuning/runs/run_001/10_relatorio_fine_tuning.json",
    }

    print("\n[1/3] LENDO DINAMICAMENTE OS RELATÓRIOS INDIVIDUAIS")

    dados_modelos: dict[str, dict] = {}
    abordagens: list[str] = []
    acuracias: list[float] = []
    tempos: list[float] = []

    for nome_modelo, caminho in caminhos_relatorios.items():
        if caminho.is_file():
            conteudo = json.loads(caminho.read_text(encoding="utf-8"))
            dados_modelos[nome_modelo] = conteudo

            raw_acc = conteudo.get("melhor_acuracia_validacao_pct", conteudo.get("acuracia", 0.0))
            acc = _normalizar_pct(raw_acc)
            tempo_min = float(conteudo.get("tempo_total_minutos", 0.0) or 0.0)

            abordagens.append(nome_modelo)
            acuracias.append(acc)
            tempos.append(tempo_min)
            print(f"  [OK] Carregado: {nome_modelo} -> Acurácia: {acc}% | Tempo: {tempo_min} min")
        else:
            print(f"  [AVISO] Relatório não encontrado para {nome_modelo} em: {caminho}")

    teste_externo_path = pasta_outputs / "01_cnn_scratch/runs/run_001/12_relatorio_teste_externo_cnn.json"
    teste_externo = json.loads(teste_externo_path.read_text(encoding="utf-8")) if teste_externo_path.is_file() else None

    relatorio_geral = {
        "ambiente": sistema_atual,
        "resultados_por_abordagem": dados_modelos,
        "teste_externo_cnn": teste_externo,
        "status": "consolidação dinâmica executada com sucesso",
    }

    caminho_relatorio_geral = pasta_comparativos / "11_relatorio_comparativo_geral.json"
    caminho_relatorio_geral.write_text(json.dumps(relatorio_geral, indent=4, ensure_ascii=False), encoding="utf-8")

    print(f"\n[2/3] GERANDO PAINEL COMPARATIVO COM DADOS REAIS")

    if abordagens:
        fig, ax = plt.subplots(figsize=(10, 6))
        barras = ax.bar(abordagens, acuracias, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
        ax.set_ylabel("Acurácia de Validação (%)", fontsize=10, fontweight="bold")
        ax.set_title(f"Painel Comparativo Geral - Dados Reais ({sistema_atual.upper()})", fontsize=12, fontweight="bold")
        ax.set_ylim(0, 108)
        ax.grid(axis="y", linestyle="--", alpha=0.7)

        for barra in barras:
            altura = barra.get_height()
            ax.annotate(
                f"{altura:.1f}%",
                xy=(barra.get_x() + barra.get_width() / 2, altura),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom", fontweight="bold",
            )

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