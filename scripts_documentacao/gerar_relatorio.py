import argparse
import base64
import json
import os
import platform
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
AMBIENTES_SUPORTADOS = ("windows", "linux")


def resolver_ambiente(ambiente_arg: str | None) -> str:
    if ambiente_arg is not None and str(ambiente_arg).strip():
        env = str(ambiente_arg).strip().lower()
    else:
        env = platform.system().strip().lower()

    if env not in AMBIENTES_SUPORTADOS:
        raise ValueError(
            f"Ambiente '{env}' não suportado. Valores válidos: {', '.join(AMBIENTES_SUPORTADOS)}."
        )
    return env


def caminho_saida_padrao(ambiente: str) -> str:
    return f"relatorios/{ambiente}/relatorio_{ambiente}.html"


def construir_json_paths(base_dir: Path, ambiente: str) -> dict[str, Path]:
    return {
        "hardware": base_dir / f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/08_metadados_hardware.json",
        "cnn_tempo": base_dir / f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/06_tempo_treino.json",
        "cnn_especies": base_dir / f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/07_metricas_por_classe.json",
        "tl": base_dir / f"outputs/{ambiente}/02_transfer_learning/runs/run_001/09_relatorio_transfer_learning.json",
        "ft": base_dir / f"outputs/{ambiente}/03_fine_tuning/runs/run_001/10_relatorio_fine_tuning.json",
        "comparativo": base_dir / f"relatorios/{ambiente}/comparativos/11_relatorio_comparativo_geral.json",
        "teste_externo": base_dir / f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/12_relatorio_teste_externo_cnn.json",
    }


def construir_chart_specs(ambiente: str, rotulo_env: str) -> list[dict]:
    return [
        {
            "key": "painel_comparativo",
            "cat": "comparativo",
            "titulo": f"Painel Comparativo Geral (Validação — {rotulo_env})",
            "desc": "Acurácia de validação consolidada entre CNN From Scratch, Transfer Learning e Fine-Tuning.",
            "candidates": [
                f"relatorios/{ambiente}/comparativos/11_painel_comparativo_geral.png",
                f"relatorios/{ambiente}/comparativos/11_painel_comparativo_geral.jpg",
            ],
        },
        {
            "key": "curvas_cnn",
            "cat": "cnn",
            "titulo": "CNN From Scratch — Curvas de Perda e Acurácia",
            "desc": "Evolução da perda (Cross-Entropy) e acurácia (%) ao longo das épocas executadas.",
            "candidates": [
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/06_curvas_treinamento.png",
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/06_curvas_treinamento.jpg",
            ],
        },
        {
            "key": "taxa_erro_cnn",
            "cat": "cnn",
            "titulo": "CNN From Scratch — Evolução da Taxa de Erro (%)",
            "desc": "Evolução da taxa de erro (%) em treino e validação por época.",
            "candidates": [
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/07_grafico_taxa_erro.png",
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/07_grafico_taxa_erro.jpg",
            ],
        },
        {
            "key": "matrizes_confusao",
            "cat": "cnn",
            "titulo": "CNN From Scratch — Matrizes de Confusão (Teste)",
            "desc": "Contagens absolutas e recall normalizado (%) no conjunto de teste.",
            "candidates": [
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/07_matrizes_confusao.png",
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/07_matrizes_confusao.jpg",
            ],
        },
        {
            "key": "metricas_classe",
            "cat": "cnn",
            "titulo": "CNN From Scratch — Métricas Detalhadas por Espécie",
            "desc": "Precisão, Recall e F1-Score (%) por espécie no conjunto de teste.",
            "candidates": [
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/07_metricas_por_classe.png",
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/07_metricas_por_classe.jpg",
            ],
        },
        {
            "key": "teste_externo_fig",
            "cat": "cnn",
            "titulo": "CNN From Scratch — Teste Externo Padronizado",
            "desc": "Comparação visual de inferência entre amostras de desenvolvimento e dataset externo padronizado.",
            "candidates": [
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/12_comparacao_comportamento_cnn.png",
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/12_comparacao_comportamento_cnn.jpg",
            ],
        },
        {
            "key": "curvas_tl",
            "cat": "mobilenet",
            "titulo": "MobileNetV2 (Transfer Learning) — Curvas de Aprendizado",
            "desc": "Backbone congelado; evolução da perda e da acurácia de validação.",
            "candidates": [
                f"outputs/{ambiente}/02_transfer_learning/runs/run_001/09_curvas_transfer_learning.png",
                f"outputs/{ambiente}/02_transfer_learning/runs/run_001/09_curvas_transfer_learning.jpg",
            ],
        },
        {
            "key": "curvas_ft",
            "cat": "mobilenet",
            "titulo": "MobileNetV2 (Fine-Tuning) — Curvas de Aprendizado",
            "desc": "Descongelamento de features[14:]; evolução da perda e da acurácia de validação.",
            "candidates": [
                f"outputs/{ambiente}/03_fine_tuning/runs/run_001/10_curvas_fine_tuning.png",
                f"outputs/{ambiente}/03_fine_tuning/runs/run_001/10_curvas_fine_tuning.jpg",
            ],
        },
        {
            "key": "dataset_char",
            "cat": "dataset",
            "titulo": "Caracterização Visual do Dataset (Train)",
            "desc": "Amostra representativa de cada espécie de felino no conjunto de treino.",
            "candidates": [
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/01_caracterizacao_visual_dataset.png",
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/01_caracterizacao_visual_dataset.jpg",
            ],
        },
        {
            "key": "aug_demo",
            "cat": "dataset",
            "titulo": "Demonstração das Transformações de Data Augmentation",
            "desc": "Comparação entre imagem original, flip horizontal, rotação (15°), color jitter, crop e translação afim.",
            "candidates": [
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/03_demonstracao_transformacoes.png",
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/03_demonstracao_transformacoes.jpg",
            ],
        },
    ]


def fmt_ptbr(valor: float, decimais: int = 2, sinal: bool = False) -> str:
    num = float(valor)
    prefixo = "+" if (sinal and num > 0) else ("-" if num < 0 else "")
    abs_val = abs(num)
    formatado = f"{abs_val:,.{decimais}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{prefixo}{formatado}"


def caminho_relativo_html(base_dir: Path, destino_html: Path, alvo_rel: str) -> str:
    alvo_abs = (base_dir / alvo_rel).resolve()
    pasta_html = destino_html.parent.resolve()
    return Path(os.path.relpath(alvo_abs, start=pasta_html)).as_posix()


def exigir_campos(obj: dict, campos: list[str], origem: str) -> None:
    faltantes = [c for c in campos if c not in obj or obj[c] is None]
    if faltantes:
        raise KeyError(
            f"Campos obrigatórios ausentes ou nulos em '{origem}': {', '.join(faltantes)}."
        )


def carregar_jsons(base_dir: Path, json_paths: dict[str, Path]) -> dict:
    dados = {}
    for chave, caminho in json_paths.items():
        if not caminho.exists():
            raise FileNotFoundError(f"Arquivo JSON obrigatório não encontrado: {caminho}")
        with open(caminho, "r", encoding="utf-8") as f:
            dados[chave] = json.load(f)

    exigir_campos(
        dados["hardware"],
        ["sistema_operacional", "versao_so", "arquitetura", "processador", "cpus_disponiveis", "versao_pytorch", "cuda_disponivel"],
        str(json_paths["hardware"]),
    )
    exigir_campos(
        dados["cnn_tempo"],
        ["tempo_total_segundos", "tempo_total_minutos", "tempo_medio_por_epoca_segundos", "epocas_executadas", "melhor_acuracia_validacao_pct"],
        str(json_paths["cnn_tempo"]),
    )
    if "especies" not in dados["cnn_especies"] or not isinstance(dados["cnn_especies"]["especies"], list) or not dados["cnn_especies"]["especies"]:
        raise ValueError(
            f"Lista 'especies' obrigatória ausente ou vazia em '{json_paths['cnn_especies']}'."
        )
    for idx, item in enumerate(dados["cnn_especies"]["especies"]):
        exigir_campos(
            item,
            ["especie", "suporte", "acertos", "precisao", "recall", "f1", "confusao"],
            f"{json_paths['cnn_especies']} -> especies[{idx}]",
        )
    exigir_campos(
        dados["tl"],
        ["tempo_total_segundos", "tempo_total_minutos", "tempo_medio_por_epoca_segundos", "melhor_acuracia_validacao_pct", "melhor_epoca", "epocas_totais", "learning_rate", "batch_size"],
        str(json_paths["tl"]),
    )
    exigir_campos(
        dados["ft"],
        ["tempo_total_segundos", "tempo_total_minutos", "melhor_acuracia_validacao_pct", "melhor_epoca", "epocas_totais", "learning_rate", "batch_size"],
        str(json_paths["ft"]),
    )
    exigir_campos(
        dados["comparativo"],
        ["ambiente", "resultados_por_abordagem"],
        str(json_paths["comparativo"]),
    )
    exigir_campos(
        dados["teste_externo"],
        ["dataset_externo", "seed", "dispositivo", "modelo", "resultados"],
        str(json_paths["teste_externo"]),
    )
    return dados


def resolver_graficos(base_dir: Path, destino_html: Path, chart_specs: list[dict], embutir_base64: bool = True) -> list:
    graficos = []
    for spec in chart_specs:
        encontrado = next(((base_dir / rel) for rel in spec["candidates"] if (base_dir / rel).exists()), None)
        caminhos_rel = [caminho_relativo_html(base_dir, destino_html, rel) for rel in spec["candidates"]]
        if encontrado is not None and embutir_base64:
            mime = "image/png" if encontrado.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(encontrado.read_bytes()).decode("ascii")
            graficos.append({
                "key": spec["key"],
                "cat": spec["cat"],
                "titulo": spec["titulo"],
                "desc": spec["desc"],
                "src": f"data:{mime};base64,{b64}",
                "fallback": caminhos_rel[0],
                "embutido": True,
                "caminhoOrigem": encontrado.relative_to(base_dir).as_posix(),
            })
        elif encontrado is not None:
            rel_ok = encontrado.relative_to(base_dir).as_posix()
            graficos.append({
                "key": spec["key"],
                "cat": spec["cat"],
                "titulo": spec["titulo"],
                "desc": spec["desc"],
                "src": caminho_relativo_html(base_dir, destino_html, rel_ok),
                "fallback": caminhos_rel[1] if len(caminhos_rel) > 1 else caminhos_rel[0],
                "embutido": False,
                "caminhoOrigem": rel_ok,
            })
        else:
            graficos.append({
                "key": spec["key"],
                "cat": spec["cat"],
                "titulo": spec["titulo"],
                "desc": spec["desc"],
                "src": caminhos_rel[0],
                "fallback": caminhos_rel[1] if len(caminhos_rel) > 1 else caminhos_rel[0],
                "embutido": False,
                "caminhoOrigem": spec["candidates"][0],
            })
    return graficos


def _extrair_parametro_cnn(cnn_tempo: dict, comp_cnn: dict, chave: str) -> object:
    if chave in cnn_tempo and cnn_tempo[chave] is not None:
        return cnn_tempo[chave]
    if isinstance(comp_cnn, dict) and chave in comp_cnn and comp_cnn[chave] is not None:
        return comp_cnn[chave]
    return "N/D"


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title id="pageTitle">Relatório Técnico — Ambiente | projeto-cnn-gatitos</title>
  <style>
    :root {
      --bg: #f4f6f9;
      --surface: #ffffff;
      --surface-alt: #f8fafc;
      --primary: #162e4d;
      --primary-light: #2e6b9e;
      --accent: #0f766e;
      --warn: #b45309;
      --danger: #b91c1c;
      --text: #1f2937;
      --text-muted: #4b5563;
      --border: #d1d9e4;
      --shadow: 0 2px 8px rgba(22, 46, 77, 0.06);
      --radius: 8px;
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    html { scroll-behavior: smooth; }
    body {
      font-family: var(--font-sans);
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
      font-size: 15px;
    }

    header.topbar {
      background: var(--primary);
      color: #fff;
      padding: 1.5rem 2rem;
      border-bottom: 4px solid var(--primary-light);
    }
    .topbar-inner {
      max-width: 1280px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 1rem;
    }
    .eyebrow {
      text-transform: uppercase;
      letter-spacing: 0.08em;
      font-size: 0.75rem;
      color: #93c5fd;
      font-weight: 700;
    }
    header.topbar h1 {
      font-size: 1.65rem;
      font-weight: 700;
      margin-top: 0.2rem;
    }
    .subtitle {
      color: #cbd5e1;
      font-size: 0.92rem;
      margin-top: 0.25rem;
    }
    .env-badge {
      background: rgba(255,255,255,0.12);
      border: 1px solid rgba(255,255,255,0.24);
      padding: 0.45rem 0.85rem;
      border-radius: 6px;
      font-size: 0.82rem;
      font-family: var(--font-mono);
    }

    nav.section-nav {
      position: sticky;
      top: 0;
      z-index: 50;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      box-shadow: 0 1px 4px rgba(0,0,0,0.04);
    }
    .nav-inner {
      max-width: 1280px;
      margin: 0 auto;
      padding: 0 2rem;
      display: flex;
      gap: 0.5rem;
      overflow-x: auto;
    }
    .nav-inner a {
      text-decoration: none;
      color: var(--text-muted);
      font-weight: 600;
      font-size: 0.9rem;
      padding: 0.85rem 1.1rem;
      border-bottom: 3px solid transparent;
      white-space: nowrap;
      transition: all 0.15s ease;
    }
    .nav-inner a:hover, .nav-inner a.active {
      color: var(--primary);
      border-bottom-color: var(--primary-light);
    }

    main.container {
      max-width: 1280px;
      margin: 1.75rem auto 3rem;
      padding: 0 2rem;
      display: flex;
      flex-direction: column;
      gap: 2rem;
    }

    section.block {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 1.75rem 2rem;
      scroll-margin-top: 3.75rem;
    }
    .block-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 0.5rem;
      border-bottom: 2px solid var(--bg);
      padding-bottom: 0.75rem;
      margin-bottom: 1.25rem;
    }
    .block-tag {
      font-family: var(--font-mono);
      font-size: 0.78rem;
      font-weight: 700;
      color: var(--primary-light);
      background: #eff6ff;
      padding: 0.2rem 0.55rem;
      border-radius: 4px;
    }
    h2 { font-size: 1.35rem; color: var(--primary); }
    h3 { font-size: 1.05rem; color: var(--primary); margin: 1.35rem 0 0.65rem; }
    p { margin-bottom: 0.8rem; color: var(--text); }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 1rem;
      margin: 1rem 0 1.5rem;
    }
    .kpi-card {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-left: 4px solid var(--primary-light);
      border-radius: 6px;
      padding: 1rem 1.1rem;
    }
    .kpi-card.highlight { border-left-color: var(--accent); }
    .kpi-label {
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-muted);
      font-weight: 700;
    }
    .kpi-value {
      font-size: 1.65rem;
      font-weight: 700;
      color: var(--primary);
      margin: 0.25rem 0;
      font-variant-numeric: tabular-nums;
    }
    .kpi-detail { font-size: 0.82rem; color: var(--text-muted); }

    .grid-2 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 1.25rem;
      margin-top: 0.75rem;
    }
    .card {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 1.15rem 1.25rem;
    }
    .card h4 { color: var(--primary); font-size: 0.96rem; margin-bottom: 0.55rem; }
    ul.clean-list {
      padding-left: 1.2rem;
      display: flex;
      flex-direction: column;
      gap: 0.4rem;
    }
    ul.clean-list li { font-size: 0.92rem; }
    code {
      font-family: var(--font-mono);
      font-size: 0.84em;
      background: #eef2f6;
      padding: 0.12rem 0.35rem;
      border-radius: 4px;
      color: #0f172a;
    }

    .analysis-stack {
      display: flex;
      flex-direction: column;
      gap: 1.15rem;
      margin-top: 0.5rem;
    }
    article.analysis-item {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-left: 4px solid var(--primary-light);
      border-radius: 6px;
      padding: 1.15rem 1.4rem;
    }
    article.analysis-item h3 {
      margin: 0 0 0.55rem;
      font-size: 1.05rem;
      color: var(--primary);
    }
    article.analysis-item p:last-child,
    article.analysis-item ul:last-child {
      margin-bottom: 0;
    }

    .table-controls {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
      margin: 0.75rem 0;
    }
    .table-controls input, .table-controls select {
      padding: 0.45rem 0.75rem;
      border: 1px solid var(--border);
      border-radius: 5px;
      font-size: 0.88rem;
      background: #fff;
    }
    .table-wrap {
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 6px;
      margin-bottom: 1rem;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.89rem;
      font-variant-numeric: tabular-nums;
    }
    th, td {
      padding: 0.65rem 0.85rem;
      text-align: left;
      border-bottom: 1px solid var(--border);
    }
    th {
      background: #eef2f7;
      color: var(--primary);
      font-weight: 700;
      cursor: pointer;
      user-select: none;
      white-space: nowrap;
    }
    th:hover { background: #e2e8f0; }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: #f8fafc; }
    .num { text-align: right; }

    .pill {
      display: inline-block;
      padding: 0.15rem 0.5rem;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 700;
    }
    .pill-ok { background: #dcfce7; color: #166534; }
    .pill-err { background: #fee2e2; color: #991b1b; }
    .pill-na { background: #fef3c7; color: #92400e; }

    .bar-chart {
      display: flex;
      flex-direction: column;
      gap: 0.85rem;
      margin: 1rem 0;
    }
    .bar-row {
      display: grid;
      grid-template-columns: 210px 1fr 85px;
      align-items: center;
      gap: 0.75rem;
    }
    .bar-label { font-weight: 600; font-size: 0.88rem; }
    .bar-track {
      background: #e5e9f0;
      height: 22px;
      border-radius: 4px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      border-radius: 4px;
      transition: width 0.35s ease;
    }
    .bar-val {
      font-family: var(--font-mono);
      font-size: 0.86rem;
      font-weight: 700;
      text-align: right;
    }

    .tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
      margin: 0.85rem 0 0.75rem;
    }
    .tab-btn {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 0.45rem 0.85rem;
      border-radius: 5px;
      font-size: 0.84rem;
      font-weight: 600;
      cursor: pointer;
    }
    .tab-btn.active {
      background: var(--primary);
      color: #fff;
      border-color: var(--primary);
    }
    .tab-meta {
      font-size: 0.85rem;
      color: var(--text-muted);
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.6rem 0.9rem;
      margin-bottom: 1rem;
    }
    .carousel-shell {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1.15rem 1.25rem;
    }
    .carousel-toolbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.75rem;
      margin-bottom: 0.9rem;
    }
    .carousel-counter {
      font-family: var(--font-mono);
      font-size: 0.84rem;
      font-weight: 700;
      color: var(--primary);
      background: #eef2f7;
      padding: 0.25rem 0.65rem;
      border-radius: 999px;
    }
    .carousel-arrows {
      display: flex;
      gap: 0.5rem;
    }
    .nav-arrow {
      background: #fff;
      border: 1px solid var(--border);
      color: var(--primary);
      padding: 0.42rem 0.85rem;
      border-radius: 5px;
      font-size: 0.85rem;
      font-weight: 700;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .nav-arrow:hover:not(:disabled) {
      background: var(--primary);
      color: #fff;
      border-color: var(--primary);
    }
    .nav-arrow:disabled {
      opacity: 0.42;
      cursor: not-allowed;
    }
    figure.carousel-slide {
      margin: 0;
      display: flex;
      flex-direction: column;
      gap: 0.7rem;
    }
    .img-frame {
      background: #fff;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      padding: 0.75rem;
      text-align: center;
      min-height: 280px;
      max-height: 540px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }
    .img-frame img {
      max-width: 100%;
      max-height: 510px;
      width: auto;
      height: auto;
      object-fit: contain;
      border-radius: 4px;
      cursor: zoom-in;
    }
    .carousel-dots {
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
      margin-top: 0.85rem;
      padding-top: 0.75rem;
      border-top: 1px solid var(--border);
    }
    .carousel-dot {
      background: #fff;
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-family: var(--font-mono);
      font-size: 0.78rem;
      font-weight: 700;
      min-width: 30px;
      height: 30px;
      border-radius: 5px;
      cursor: pointer;
    }
    .carousel-dot.active {
      background: var(--primary-light);
      color: #fff;
      border-color: var(--primary-light);
    }
    .img-fallback {
      font-size: 0.83rem;
      color: var(--text-muted);
      padding: 1.25rem;
    }
    figcaption { font-size: 0.84rem; color: var(--text-muted); }
    figcaption strong { color: var(--primary); display: block; margin-bottom: 0.15rem; }

    .callout {
      border-left: 4px solid var(--primary-light);
      background: #f0f7ff;
      padding: 0.95rem 1.15rem;
      border-radius: 0 6px 6px 0;
      margin: 0.9rem 0;
      font-size: 0.92rem;
    }
    .callout.warn {
      border-left-color: var(--warn);
      background: #fffbeb;
    }

    footer.doc-footer {
      max-width: 1280px;
      margin: 0 auto 2.5rem;
      padding: 0 2rem;
      font-size: 0.82rem;
      color: var(--text-muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 0.5rem;
    }

    .modal {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(15, 23, 42, 0.85);
      z-index: 100;
      padding: 2rem;
      align-items: center;
      justify-content: center;
    }
    .modal.open { display: flex; }
    .modal img {
      max-width: 95vw;
      max-height: 90vh;
      background: #fff;
      padding: 0.5rem;
      border-radius: 6px;
    }

    .overview-split {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 1.25rem;
      margin: 0.75rem 0 0.25rem;
    }
    .overview-panel {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 1.1rem 1.25rem;
    }
    .overview-panel h3 {
      margin: 0 0 0.75rem;
      font-size: 1rem;
    }
    .spec-list {
      display: flex;
      flex-direction: column;
      gap: 0.55rem;
    }
    .spec-row {
      display: grid;
      grid-template-columns: 145px 1fr;
      gap: 0.65rem;
      font-size: 0.89rem;
      padding-bottom: 0.5rem;
      border-bottom: 1px dashed #e2e8f0;
    }
    .spec-row:last-child {
      border-bottom: none;
      padding-bottom: 0;
    }
    .spec-row dt {
      font-weight: 700;
      color: var(--text-muted);
    }
    .spec-row dd {
      color: var(--text);
    }

    @media (max-width: 720px) {
      .spec-row { grid-template-columns: 1fr; gap: 0.2rem; }
      .figure-grid { grid-template-columns: 1fr; }
      .bar-row { grid-template-columns: 1fr; gap: 0.25rem; }
      .bar-val { text-align: left; }
      section.block { padding: 1.25rem; }
    }
  </style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div>
      <div class="eyebrow">PD&I Aplicado · Residência Tecnológica · projeto-cnn-gatitos</div>
      <h1 id="mainTitle">Relatório Técnico de Experimentos</h1>
      <p class="subtitle">Avaliação comparativa entre CNN treinada do zero, Transfer Learning e Fine-Tuning com MobileNetV2 na classificação de espécies de felinos</p>
    </div>
    <div class="env-badge" id="envBadge"></div>
  </div>
</header>

<nav class="section-nav" aria-label="Navegação principal">
  <div class="nav-inner">
    <a href="#visao-geral" class="active">1. Visão Geral</a>
    <a href="#resultados">2. Resultados</a>
    <a href="#analise">3. Análise</a>
    <a href="#conclusao">4. Conclusão</a>
  </div>
</nav>

<main class="container">

  <section id="visao-geral" class="block">
    <div class="block-header">
      <h2>1. Visão Geral</h2>
      <span class="block-tag">BLOCO 01 · ESCOPO E METODOLOGIA</span>
    </div>

    <p id="escopoIntro"></p>

    <div class="overview-split">
      <div class="overview-panel">
        <h3>Pipeline de Dados e Reprodutibilidade</h3>
        <dl class="spec-list">
          <div class="spec-row">
            <dt>Base principal</dt>
            <dd><code>gpiosenka/cats-in-the-wild-image-classification</code> (<code>01_explorar_dataset.py</code>)</dd>
          </div>
          <div class="spec-row">
            <dt>Particionamento</dt>
            <dd>Divisão estratificada por classe em <code>80% treino / 10% validação / 10% teste</code> com <code>seed = 42</code> (<code>02_redividir_dados.py</code>)</dd>
          </div>
          <div class="spec-row">
            <dt>Balanceamento (train)</dt>
            <dd><em>Data augmentation</em> offline até <strong>1.000 imagens/classe</strong>: flip horizontal, rotação (±15°), <em>color jitter</em>, <em>random resized crop</em> e translação afim (<code>03_data_augmentation.py</code>)</dd>
          </div>
          <div class="spec-row">
            <dt>Pré-processamento</dt>
            <dd>Entrada em <code>128 × 128 px</code> com normalização ImageNet (<code>mean=[0.485, 0.456, 0.406]</code>, <code>std=[0.229, 0.224, 0.225]</code>)</dd>
          </div>
        </dl>
      </div>

      <div class="overview-panel">
        <h3 id="hwPanelTitle">Ambiente Computacional Auditado</h3>
        <dl class="spec-list" id="hwList"></dl>
      </div>
    </div>

    <h3>Abordagens Avaliadas</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Abordagem</th>
            <th>Script</th>
            <th>Arquitetura e Estratégia de Treino</th>
            <th>Hiperparâmetros Principais</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>CNN From Scratch</strong></td>
            <td><code>05_modelo_cnn.py</code><br/><code>06_treinar_modelo.py</code></td>
            <td>3 blocos convolucionais (<code>3→16→32→64</code>, kernel 3×3, BatchNorm2d, ReLU, MaxPool2d), <code>AdaptiveAvgPool2d(4,4)</code> e classificador denso (<code>1024→128→10</code>, Dropout 0,3).</td>
            <td><code>lr = 0.001</code> (Adam, <code>weight_decay=1e-4</code>), <code>ReduceLROnPlateau</code> (fator 0,5, paciência 2), <em>early stopping</em> (paciência 3, máx. 20 épocas).</td>
          </tr>
          <tr>
            <td><strong>Transfer Learning</strong></td>
            <td><code>09_transfer_learning_mobilenet.py</code></td>
            <td>Backbone <code>MobileNetV2</code> (pesos <code>DEFAULT</code>) integralmente congelado; substituição da cabeça classificadora por <code>Dropout(0.2) + Linear(1280, 10)</code>.</td>
            <td><code>lr = 0.001</code> (Adam apenas no classificador), <code>batch_size = 32</code>, 10 épocas fixas, checkpoint por maior acurácia de validação.</td>
          </tr>
          <tr>
            <td><strong>Fine-Tuning</strong></td>
            <td><code>10_fine_tuning_mobilenet.py</code></td>
            <td>Backbone <code>MobileNetV2</code> com blocos iniciais congelados e descongelamento seletivo dos blocos finais (<code>features[14:]</code>) junto à cabeça <code>Dropout(0.2) + Linear</code>.</td>
            <td><code>lr = 0.0001</code> (Adam nos parâmetros treináveis), <code>batch_size = 32</code>, 10 épocas fixas, checkpoint por maior acurácia de validação.</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <section id="resultados" class="block">
    <div class="block-header">
      <h2>2. Resultados Experimentais</h2>
      <span class="block-tag">BLOCO 02 · MÉTRICAS, TABELAS E VISUALIZAÇÕES</span>
    </div>

    <div class="kpi-grid" id="kpiGrid"></div>

    <h3>2.1. Consolidação Geral das Três Abordagens (Validação e Tempo de Execução)</h3>
    <p>Os indicadores abaixo são carregados automaticamente de <code>06_tempo_treino.json</code>, <code>09_relatorio_transfer_learning.json</code>, <code>10_relatorio_fine_tuning.json</code> e <code>11_relatorio_comparativo_geral.json</code>.</p>

    <div class="table-wrap">
      <table id="tabelaAbordagens">
        <thead>
          <tr>
            <th>Abordagem</th>
            <th>Modelo</th>
            <th class="num">Melhor Acc Val (%)</th>
            <th class="num">Melhor Época</th>
            <th class="num">Épocas Exec.</th>
            <th class="num">Learning Rate</th>
            <th class="num">Tempo Total (s)</th>
            <th class="num">Tempo Total (min)</th>
            <th class="num">Média / Época (s)</th>
          </tr>
        </thead>
        <tbody id="tbodyAbordagens"></tbody>
      </table>
    </div>

    <div class="card">
      <h4>Comparativo Visual Dinâmico — Acurácia de Validação (%) vs. Tempo de Execução</h4>
      <div class="table-controls">
        <label for="metricSelect"><strong>Indicador exibido:</strong></label>
        <select id="metricSelect">
          <option value="acc">Melhor Acurácia de Validação (%)</option>
          <option value="tempo_total">Tempo Total de Treinamento (minutos)</option>
          <option value="tempo_epoca">Tempo Médio por Época (segundos)</option>
        </select>
      </div>
      <div class="bar-chart" id="dynamicBarChart"></div>
    </div>

    <h3>2.2. Desempenho por Espécie no Conjunto de Teste — CNN From Scratch</h3>
    <p id="descEspecies"></p>

    <div class="table-controls">
      <input type="text" id="filtroEspecie" placeholder="Filtrar espécie ou confusão..." aria-label="Filtrar espécie" />
      <span style="font-size:0.83rem; color:var(--text-muted);">Clique nos cabeçalhos das colunas para ordenar</span>
    </div>

    <div class="table-wrap">
      <table id="tabelaEspecies">
        <thead>
          <tr>
            <th data-col="especie">Espécie</th>
            <th class="num" data-col="suporte">Amostras Teste (n)</th>
            <th class="num" data-col="acertos">Acertos</th>
            <th class="num" data-col="precisao">Precisão (%)</th>
            <th class="num" data-col="recall">Recall (%)</th>
            <th class="num" data-col="f1">F1-Score (%)</th>
            <th data-col="confusao">Principal Confusão Observada</th>
          </tr>
        </thead>
        <tbody id="tbodyEspecies"></tbody>
      </table>
    </div>

    <h3>2.3. Avaliação de Generalização Externa — CNN From Scratch</h3>
    <p id="descExterno"></p>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Origem</th>
            <th>Arquivo Avaliado</th>
            <th>Classe Real</th>
            <th>Classe Predita</th>
            <th class="num">Confiança (%)</th>
            <th>Compatibilidade</th>
            <th>Resultado</th>
          </tr>
        </thead>
        <tbody id="tbodyExterno"></tbody>
      </table>
    </div>

    <h3>2.4. Evidências Visuais Originais do Experimento</h3>
    <p>Selecione uma etapa experimental nas abas abaixo para inspecionar os gráficos correspondentes ou clique sobre qualquer figura para ampliá-la.</p>

    <div class="tabs" role="tablist" id="categoryTabs"></div>

    <div class="tab-meta" id="tabMeta"></div>
    <div class="carousel-shell" id="carouselShell">
      <div class="carousel-toolbar">
        <span class="carousel-counter" id="carouselCounter"></span>
        <div class="carousel-arrows">
          <button type="button" class="nav-arrow" id="prevSlideBtn" aria-label="Imagem anterior">← Anterior</button>
          <button type="button" class="nav-arrow" id="nextSlideBtn" aria-label="Próxima imagem">Próxima →</button>
        </div>
      </div>
      <div id="figureGrid"></div>
      <div class="carousel-dots" id="carouselDots" aria-label="Seleção direta de figura"></div>
    </div>
  </section>

  <section id="analise" class="block">
    <div class="block-header">
      <h2>3. Análise Técnica</h2>
      <span class="block-tag">BLOCO 03 · INTERPRETAÇÃO BASEADA EM EVIDÊNCIAS</span>
    </div>

    <div class="analysis-stack" id="analysisStack"></div>

    <div class="callout warn">
      <strong>Nota de Auditoria sobre o Teste Externo (<code>cougar</code> vs. <code>PUMA</code>):</strong> No JSON <code>12_relatorio_teste_externo_cnn.json</code>, duas imagens externas rotuladas como <code>cougar</code> (<code>Image_22.jpg</code> e <code>Image_13.jpg</code>) foram preditas pelo modelo como <code>PUMA</code> (confianças de <code>92,48%</code> e <code>51,03%</code>). Como o script <code>12_teste_externo_cnn.py</code> verifica compatibilidade por igualdade literal de strings (<code>classe_real.casefold() in classes_compativeis</code>), essas duas amostras foram marcadas como <code>classes_compativeis: false</code> e excluídas do cálculo da acurácia externa (<code>2/3 = 66,67%</code>). Biologicamente, <em>cougar</em> e <em>puma</em> designam a mesma espécie (<em>Puma concolor</em>), o que indica acerto semântico nas duas amostras.
    </div>
  </section>

  <section id="conclusao" class="block">
    <div class="block-header">
      <h2>4. Conclusão e Síntese Técnica</h2>
      <span class="block-tag">BLOCO 04 · ACHADOS E DELIMITAÇÕES</span>
    </div>

    <div class="overview-split" id="conclusaoSplit"></div>

    <div class="callout" id="regenCallout"></div>
  </section>

</main>

<footer class="doc-footer" id="docFooter"></footer>

<div class="modal" id="imgModal" role="dialog" aria-modal="true" aria-label="Visualização ampliada">
  <img id="modalImg" src="" alt="Gráfico ampliado" />
</div>

<script>
  const DATA = /*__REPORT_DATA_JSON__*/;

  const CAT_CONFIG = [
    {
      cat: "comparativo",
      label: "Comparativo Geral",
      desc: () => `Etapa consolidada: visão comparativa da acurácia de validação entre as três arquiteturas avaliadas no ambiente ${DATA.rotuloAmbiente}.`
    },
    {
      cat: "cnn",
      label: "CNN From Scratch",
      desc: () => "Etapa CNN From Scratch: evolução de perda, taxa de erro, matrizes de confusão, métricas por espécie e teste externo padronizado."
    },
    {
      cat: "mobilenet",
      label: "MobileNetV2 TL & FT",
      desc: () => "Etapa MobileNetV2: curvas de treino e validação para Transfer Learning (backbone congelado) e Fine-Tuning (features[14:])."
    },
    {
      cat: "dataset",
      label: "Dataset & Augmentation",
      desc: () => "Etapa de Dados: caracterização visual das classes e demonstração das transformações aplicadas no data augmentation."
    }
  ];

  let activeCat = CAT_CONFIG[0].cat;
  let slideIndex = 0;

  function getFilteredCharts(cat) {
    return DATA.graficos.filter(g => g.cat === cat);
  }

  function renderCategoryTabs() {
    const tabsEl = document.getElementById("categoryTabs");
    tabsEl.innerHTML = CAT_CONFIG.map(cfg => {
      const count = getFilteredCharts(cfg.cat).length;
      const isActive = cfg.cat === activeCat;
      return `<button type="button" class="tab-btn ${isActive ? "active" : ""}" data-cat="${cfg.cat}">${cfg.label} (${count})</button>`;
    }).join("");

    tabsEl.querySelectorAll(".tab-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        tabsEl.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        applyCategoryFilter(btn.getAttribute("data-cat"));
      });
    });
  }

  function renderCarouselSlide() {
    const items = getFilteredCharts(activeCat);
    const grid = document.getElementById("figureGrid");
    const counter = document.getElementById("carouselCounter");
    const prevBtn = document.getElementById("prevSlideBtn");
    const nextBtn = document.getElementById("nextSlideBtn");
    const dotsEl = document.getElementById("carouselDots");
    const cfg = CAT_CONFIG.find(c => c.cat === activeCat);
    const desc = cfg ? cfg.desc() : "";

    if (!items.length) {
      grid.innerHTML = `<div class="img-fallback">Nenhuma figura nesta categoria.</div>`;
      counter.textContent = "0 / 0";
      prevBtn.disabled = true;
      nextBtn.disabled = true;
      dotsEl.innerHTML = "";
      document.getElementById("tabMeta").innerHTML = `<strong>Categoria sem figuras:</strong> ${desc}`;
      return;
    }

    if (slideIndex < 0) slideIndex = 0;
    if (slideIndex >= items.length) slideIndex = items.length - 1;

    const g = items[slideIndex];
    counter.textContent = `Figura ${slideIndex + 1} de ${items.length}`;
    prevBtn.disabled = slideIndex === 0;
    nextBtn.disabled = slideIndex === items.length - 1;

    document.getElementById("tabMeta").innerHTML =
      `<strong>${items.length} ${items.length === 1 ? "figura na etapa" : "figuras na etapa"}:</strong> ${desc}`;

    grid.innerHTML = `
      <figure class="carousel-slide">
        <div class="img-frame">
          <img
            src="${g.src}"
            data-fallback="${g.fallback}"
            data-origin="${g.caminhoOrigem}"
            alt="${g.titulo}"
            loading="lazy"
            onerror="handleImgError(this)"
            onclick="openModal(this.src)"
          />
        </div>
        <figcaption>
          <strong>${g.titulo}</strong>
          ${g.desc}
        </figcaption>
      </figure>
    `;

    dotsEl.innerHTML = items.map((item, idx) => `
      <button
        type="button"
        class="carousel-dot ${idx === slideIndex ? "active" : ""}"
        data-slide="${idx}"
        title="${item.titulo}"
        aria-label="Ir para figura ${idx + 1}: ${item.titulo}"
      >${idx + 1}</button>
    `).join("");

    dotsEl.querySelectorAll(".carousel-dot").forEach(btn => {
      btn.addEventListener("click", () => {
        slideIndex = Number(btn.getAttribute("data-slide"));
        renderCarouselSlide();
      });
    });
  }

  function applyCategoryFilter(cat) {
    activeCat = cat;
    slideIndex = 0;
    renderCarouselSlide();
  }

  function formatPtBr(val, decimals = 2, signed = false) {
    const num = Number(val);
    if (!Number.isFinite(num)) return "N/D";
    const prefix = signed && num > 0 ? "+" : "";
    const absStr = Math.abs(num).toLocaleString("pt-BR", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals
    });
    return `${num < 0 ? "-" : prefix}${absStr}`;
  }

  function renderHeaderAndIntro() {
    document.title = `Relatório Técnico — Ambiente ${DATA.rotuloAmbiente} | projeto-cnn-gatitos`;
    document.getElementById("mainTitle").textContent = `Relatório Técnico de Experimentos — Ambiente ${DATA.rotuloAmbiente}`;
    document.getElementById("hwPanelTitle").textContent = `Ambiente Computacional Auditado (${DATA.rotuloAmbiente})`;

    const especiesTxt = DATA.especiesTesteCNN.map(e => `<code>${e.especie}</code>`).join(", ");
    document.getElementById("escopoIntro").innerHTML =
      `Este documento consolida os experimentos executados no ambiente <strong>${DATA.rotuloAmbiente}</strong> para classificação supervisionada de imagens de <strong>${DATA.especiesTesteCNN.length} espécies de felinos selvagens</strong> (${especiesTxt}). O objetivo técnico é mensurar o ganho de acurácia, a estabilidade de convergência e o custo temporal de execução ao comparar uma rede convolucional proprietária treinada do zero com estratégias de transferência de aprendizado baseadas em <code>MobileNetV2</code>.`;
  }

  function renderHardware() {
    const hw = DATA.hardware;
    const gpuTxt = hw.cuda_disponivel ? `${hw.gpu_nome} (CUDA ativo)` : `${hw.gpu_nome} (cuda_disponivel = false)`;
    document.getElementById("envBadge").textContent =
      `${hw.sistema_operacional} ${hw.versao_so} · ${hw.cpus_disponiveis} núcleos · PyTorch ${hw.versao_pytorch}`;

    document.getElementById("hwList").innerHTML = `
      <div class="spec-row"><dt>Sistema Operacional</dt><dd>${hw.sistema_operacional} ${hw.versao_so} (<code>${hw.arquitetura}</code>)</dd></div>
      <div class="spec-row"><dt>Processador</dt><dd><code>${hw.processador}</code> (${formatPtBr(hw.cpus_disponiveis, 0)} CPUs lógicas)</dd></div>
      <div class="spec-row"><dt>Framework</dt><dd>PyTorch <code>${hw.versao_pytorch}</code> · ${gpuTxt}</dd></div>
      <div class="spec-row"><dt>DataLoader</dt><dd><code>batch_size = ${DATA.abordagens[0].batchSize}</code> (<code>04_carregamento_dataset.py</code>)</dd></div>
      <div class="spec-row"><dt>Fonte auditada</dt><dd><code>08_metadados_hardware.json</code></dd></div>
    `;
  }

  function renderKPIs() {
    document.getElementById("kpiGrid").innerHTML = DATA.kpis.map(k => `
      <div class="kpi-card ${k.highlight ? 'highlight' : ''}">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value">${k.value}</div>
        <div class="kpi-detail">${k.detail}</div>
      </div>
    `).join("");
  }

  function renderAbordagens() {
    document.getElementById("tbodyAbordagens").innerHTML = DATA.abordagens.map(a => `
      <tr>
        <td><strong>${a.nome}</strong></td>
        <td>${a.modelo}</td>
        <td class="num"><strong>${formatPtBr(a.accVal, 2)}%</strong></td>
        <td class="num">${a.melhorEpoca}</td>
        <td class="num">${a.epocasExec}</td>
        <td class="num"><code>${a.lr}</code></td>
        <td class="num">${formatPtBr(a.tempoSeg, 2)}</td>
        <td class="num">${formatPtBr(a.tempoMin, 2)}</td>
        <td class="num">${a.tempoEpoca !== null && a.tempoEpoca !== undefined ? formatPtBr(a.tempoEpoca, 2) : 'N/D'}</td>
      </tr>
    `).join("");
  }

  function renderBarChart(mode = "acc") {
    const configs = {
      acc: { key: "accVal", max: 100, suffix: "%" },
      tempo_total: { key: "tempoMin", max: Math.max(30, ...DATA.abordagens.map(a => Number(a.tempoMin || 0))), suffix: " min" },
      tempo_epoca: { key: "tempoEpoca", max: Math.max(180, ...DATA.abordagens.map(a => Number(a.tempoEpoca || 0))), suffix: " s" }
    };
    const cfg = configs[mode];
    document.getElementById("dynamicBarChart").innerHTML = DATA.abordagens.map(a => {
      const val = Number(a[cfg.key] || 0);
      const pct = Math.min(100, (val / cfg.max) * 100);
      return `
        <div class="bar-row">
          <div class="bar-label">${a.nome}</div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${pct.toFixed(1)}%; background:${a.cor};"></div>
          </div>
          <div class="bar-val">${formatPtBr(val, 2)}${cfg.suffix}</div>
        </div>
      `;
    }).join("");
  }

  let sortCol = "f1";
  let sortAsc = false;

  function renderEspecies() {
    const meta = DATA.testeEspeciesMeta;
    document.getElementById("descEspecies").innerHTML =
      `A avaliação detalhada no conjunto de teste (<code>dados_reorganizados/test</code>, <strong>${formatPtBr(meta.total_imagens, 0)} imagens</strong>) foi executada por <code>07_avaliar_modelo.py</code> sobre <code>melhor_modelo.pt</code>. Os valores abaixo são carregados de <code>07_metricas_por_classe.json</code> e refletem as saídas de <code>07_matrizes_confusao</code> e <code>07_metricas_por_classe</code>.`;

    const query = document.getElementById("filtroEspecie").value.trim().toLowerCase();
    const rows = DATA.especiesTesteCNN
      .filter(r => r.especie.toLowerCase().includes(query) || r.confusao.toLowerCase().includes(query))
      .sort((a, b) => {
        const v1 = a[sortCol], v2 = b[sortCol];
        if (typeof v1 === "number") return sortAsc ? v1 - v2 : v2 - v1;
        return sortAsc ? String(v1).localeCompare(String(v2)) : String(v2).localeCompare(String(v1));
      });

    document.getElementById("tbodyEspecies").innerHTML = rows.map(r => `
      <tr>
        <td><strong>${r.especie}</strong></td>
        <td class="num">${r.suporte}</td>
        <td class="num">${r.acertos}</td>
        <td class="num">${formatPtBr(r.precisao, 1)}%</td>
        <td class="num">${formatPtBr(r.recall, 1)}%</td>
        <td class="num"><strong>${formatPtBr(r.f1, 1)}%</strong></td>
        <td>${r.confusao}</td>
      </tr>
    `).join("");
  }

  function renderExterno() {
    const meta = DATA.testeExternoMeta;
    const indDev = meta.indicadores_dev;
    const indExt = meta.indicadores_ext;
    document.getElementById("descExterno").innerHTML =
      `O script <code>12_teste_externo_cnn.py</code> submeteu <code>${meta.modelo}</code> a uma amostragem padronizada (<code>seed = ${meta.seed}</code>, <code>${formatPtBr(indDev.total_imagens, 0)}</code> imagens por origem), obtendo <strong>${formatPtBr(indDev.acuracia_percentual, 1)}%</strong> de acurácia no split interno (confiança média <strong>${formatPtBr(indDev.confianca_media_percentual, 2)}%</strong>) e <strong>${formatPtBr(indExt.acuracia_percentual, 2)}%</strong> nas classes literalmente compatíveis de <code>${meta.dataset_externo}</code> (confiança média <strong>${formatPtBr(indExt.confianca_media_percentual, 2)}%</strong>).`;

    document.getElementById("tbodyExterno").innerHTML = DATA.testeExterno.map(r => {
      let badge = '<span class="pill pill-na">Não comparável (sinônimo)</span>';
      if (r.acertou === true) badge = '<span class="pill pill-ok">Acerto</span>';
      if (r.acertou === false) badge = '<span class="pill pill-err">Erro</span>';

      return `
        <tr>
          <td>${r.origem}</td>
          <td><code>${r.arquivo}</code></td>
          <td>${r.real}</td>
          <td><strong>${r.pred}</strong></td>
          <td class="num">${formatPtBr(r.conf, 2)}%</td>
          <td>${r.comp ? "Sim" : "Não (literal)"}</td>
          <td>${badge}</td>
        </tr>
      `;
    }).join("");
  }

  function renderAnaliseEConclusao() {
    const cnn = DATA.abordagens[0];
    const tl = DATA.abordagens[1];
    const ft = DATA.abordagens[2];
    const melhor = [...DATA.abordagens].sort((a, b) => b.accVal - a.accVal)[0];
    const rapido = [...DATA.abordagens].sort((a, b) => a.tempoMin - b.tempoMin)[0];
    const ganhoMelhor = (melhor.accVal - cnn.accVal).toFixed(2);
    const ganhoRelMelhor = cnn.accVal > 0 ? (((melhor.accVal - cnn.accVal) / cnn.accVal) * 100).toFixed(2) : "0.00";
    const ganhoTl = (tl.accVal - cnn.accVal).toFixed(2);
    const ganhoRelTl = cnn.accVal > 0 ? (((tl.accVal - cnn.accVal) / cnn.accVal) * 100).toFixed(2) : "0.00";
    const diffTempoPct = cnn.tempoMin > 0 ? (((ft.tempoMin - cnn.tempoMin) / cnn.tempoMin) * 100).toFixed(2) : "0.00";
    const diffTempoMin = (ft.tempoMin - cnn.tempoMin).toFixed(2);

    document.getElementById("analysisStack").innerHTML = `
      <article class="analysis-item">
        <h3>3.1. Salto de Capacidade Representacional com MobileNetV2</h3>
        <p>A substituição da CNN rasa de 3 blocos (<code>${formatPtBr(cnn.accVal, 2)}%</code> de acurácia máxima de validação) pelo backbone pré-treinado <code>MobileNetV2</code> elevou a acurácia de validação em <strong>${formatPtBr(ganhoTl, 2, true)} pontos percentuais</strong> no Transfer Learning (<code>${formatPtBr(tl.accVal, 2)}%</code>, ganho relativo de <code>${formatPtBr(ganhoRelTl, 2, true)}%</code>) e em <strong>${formatPtBr(ganhoMelhor, 2, true)} pontos percentuais</strong> no Fine-Tuning (<code>${formatPtBr(melhor.accVal, 2)}%</code>, ganho relativo de <code>${formatPtBr(ganhoRelMelhor, 2, true)}%</code>).</p>
        <p>Esse comportamento confirma que filtros convolucionais pré-treinados em larga escala capturam texturas de pelagem, padrões de manchas e geometria facial de felinos de forma substancialmente mais discriminativa do que uma arquitetura treinada do zero com resolução <code>128 × 128</code>.</p>
      </article>

      <article class="analysis-item">
        <h3>3.2. Dinâmica de Convergência e Overfitting</h3>
        <ul class="clean-list">
          <li><strong>CNN From Scratch:</strong> Executou <code>${cnn.epocasExec}</code> épocas (melhor época registrada no JSON: <code>${cnn.melhorEpoca}</code>; curva em <code>06_curvas_treinamento</code>).</li>
          <li><strong>Transfer Learning:</strong> Atingiu o pico de validação (<code>${formatPtBr(tl.accVal, 2)}%</code>) na <strong>época ${tl.melhorEpoca}</strong> de <code>${tl.epocasExec}</code> épocas.</li>
          <li><strong>Fine-Tuning:</strong> O descongelamento de <code>features[14:]</code> com <code>lr = ${ft.lr}</code> atingiu o pico de validação (<code>${formatPtBr(ft.accVal, 2)}%</code>) na <strong>época ${ft.melhorEpoca}</strong> de <code>${ft.epocasExec}</code> épocas.</li>
        </ul>
      </article>

      <article class="analysis-item">
        <h3>3.3. Custo Computacional (${DATA.rotuloAmbiente})</h3>
        <p>Os tempos consolidados das três abordagens em <strong>${DATA.rotuloAmbiente}</strong> foram:</p>
        <ul class="clean-list">
          <li><strong>CNN From Scratch:</strong> <code>${formatPtBr(cnn.tempoEpoca, 2)} s/época</code> em <code>${cnn.epocasExec}</code> épocas (total <code>${formatPtBr(cnn.tempoMin, 2)} min</code>).</li>
          <li><strong>Transfer Learning:</strong> <code>${formatPtBr(tl.tempoEpoca, 2)} s/época</code> em <code>${tl.epocasExec}</code> épocas (total <code>${formatPtBr(tl.tempoMin, 2)} min</code>).</li>
          <li><strong>Fine-Tuning:</strong> <code>${formatPtBr(ft.tempoEpoca, 2)} s/época</code> em <code>${ft.epocasExec}</code> épocas (total <code>${formatPtBr(ft.tempoMin, 2)} min</code>).</li>
        </ul>
      </article>

      <article class="analysis-item">
        <h3>3.4. Padrões de Confusão por Espécie e Generalização Externa</h3>
        <p>Na avaliação em teste da CNN (<code>${formatPtBr(DATA.testeEspeciesMeta.total_acertos, 0)}/${formatPtBr(DATA.testeEspeciesMeta.total_imagens, 0)}</code> acertos = <strong>${formatPtBr(DATA.testeEspeciesMeta.acuracia_teste_pct, 2)}%</strong>), o desempenho detalhado por espécie está consolidado na tabela da seção 2.2 a partir de <code>07_metricas_por_classe.json</code>.</p>
      </article>
    `;

    const hw = DATA.hardware;
    const gpuResumo = hw.cuda_disponivel ? `${hw.gpu_nome}` : `${hw.cpus_disponiveis} CPUs lógicas`;
    document.getElementById("conclusaoSplit").innerHTML = `
      <div class="overview-panel">
        <h3>Principais Descobertas Sustentadas pelos Dados</h3>
        <dl class="spec-list">
          <div class="spec-row">
            <dt>Maior acurácia</dt>
            <dd><strong>${melhor.modelo}</strong> atingiu <strong>${formatPtBr(melhor.accVal, 2)}%</strong> de acurácia de validação na época ${melhor.melhorEpoca} (<strong>${formatPtBr(ganhoMelhor, 2, true)} p.p.</strong> vs. CNN do zero), com variação de <strong>${formatPtBr(diffTempoMin, 2, true)} min</strong> (<code>${formatPtBr(diffTempoPct, 2, true)}%</code>) no tempo total frente à CNN.</dd>
          </div>
          <div class="spec-row">
            <dt>Menor tempo total</dt>
            <dd><strong>${rapido.nome}</strong> registrou o menor tempo total de execução em <strong>${formatPtBr(rapido.tempoMin, 2)} min</strong>, atingindo <strong>${formatPtBr(tl.accVal, 2)}%</strong> de validação na época ${tl.melhorEpoca}.</dd>
          </div>
          <div class="spec-row">
            <dt>CNN do zero (3 blocos)</dt>
            <dd>Alcançou <code>${formatPtBr(cnn.accVal, 2)}%</code> na validação e <code>${formatPtBr(DATA.testeEspeciesMeta.acuracia_teste_pct, 2)}%</code> no split <code>test</code> (${DATA.especiesTesteCNN.length} espécies avaliadas).</dd>
          </div>
        </dl>
      </div>

      <div class="overview-panel">
        <h3>Escopo e Delimitações Metodológicas</h3>
        <dl class="spec-list">
          <div class="spec-row">
            <dt>Cobertura em <code>test</code></dt>
            <dd>A avaliação final no conjunto <code>test</code> (<code>07_avaliar_modelo.py</code>) corresponde à arquitetura CNN de referência; o comparativo entre as três abordagens baseia-se no split estratificado de validação.</dd>
          </div>
          <div class="spec-row">
            <dt>Critério externo</dt>
            <dd>O ensaio externo (<code>12_teste_externo_cnn.py</code>) utiliza <code>seed = ${DATA.testeExternoMeta.seed}</code> e valida compatibilidade por igualdade literal de strings.</dd>
          </div>
          <div class="spec-row">
            <dt>Recorte operacional</dt>
            <dd>Todos os tempos e métricas auditados neste documento refletem a execução no ambiente <strong>${DATA.rotuloAmbiente}</strong> (${gpuResumo}, PyTorch <code>${hw.versao_pytorch}</code>).</dd>
          </div>
        </dl>
      </div>
    `;

    document.getElementById("regenCallout").innerHTML =
      `<strong>Regeneração Reprodutível:</strong> Este documento foi gerado automaticamente por <code>scripts_documentacao/gerar_relatorio.py</code> a partir dos JSONs e evidências visuais originais de <code>outputs/${DATA.ambiente}/</code> e <code>relatorios/${DATA.ambiente}/</code>. Para atualizar o HTML após novos experimentos, execute <code>python scripts_documentacao/gerar_relatorio.py --ambiente ${DATA.ambiente}</code> na raiz do projeto.`;

    document.getElementById("docFooter").innerHTML = `
      <span>projeto-cnn-gatitos · Relatório Técnico ${DATA.rotuloAmbiente} (Gerado automaticamente a partir dos dados originais)</span>
      <span>Fontes: <code>outputs/${DATA.ambiente}/</code> e <code>relatorios/${DATA.ambiente}/</code></span>
    `;
  }

  document.getElementById("prevSlideBtn").addEventListener("click", () => {
    slideIndex -= 1;
    renderCarouselSlide();
  });

  document.getElementById("nextSlideBtn").addEventListener("click", () => {
    slideIndex += 1;
    renderCarouselSlide();
  });

  document.addEventListener("keydown", e => {
    const sec = document.getElementById("resultados");
    if (!sec || document.getElementById("imgModal").classList.contains("open")) return;
    const rect = sec.getBoundingClientRect();
    const inView = rect.top < window.innerHeight && rect.bottom > 0;
    if (!inView) return;
    if (e.key === "ArrowLeft") {
      slideIndex -= 1;
      renderCarouselSlide();
    } else if (e.key === "ArrowRight") {
      slideIndex += 1;
      renderCarouselSlide();
    }
  });

  function handleImgError(imgEl) {
    const fb = imgEl.getAttribute("data-fallback");
    const origin = imgEl.getAttribute("data-origin");
    if (fb && imgEl.src !== fb && !imgEl.dataset.triedFallback) {
      imgEl.dataset.triedFallback = "1";
      imgEl.src = fb;
      return;
    }
    imgEl.parentElement.innerHTML = `
      <div class="img-fallback">
        Arquivo visual esperado em:<br/><code>${origin}</code><br/>
        <small>Mantenha a árvore do projeto ou execute <code>python scripts_documentacao/gerar_relatorio.py --ambiente ${DATA.ambiente}</code>.</small>
      </div>
    `;
  }

  function openModal(src) {
    const modal = document.getElementById("imgModal");
    document.getElementById("modalImg").src = src;
    modal.classList.add("open");
  }

  document.getElementById("metricSelect").addEventListener("change", e => renderBarChart(e.target.value));
  document.getElementById("filtroEspecie").addEventListener("input", renderEspecies);

  document.querySelectorAll("#tabelaEspecies th[data-col]").forEach(th => {
    th.addEventListener("click", () => {
      const col = th.getAttribute("data-col");
      if (sortCol === col) sortAsc = !sortAsc;
      else { sortCol = col; sortAsc = (col === "especie" || col === "confusao"); }
      renderEspecies();
    });
  });

  document.getElementById("imgModal").addEventListener("click", e => {
    if (e.target.id === "imgModal") e.currentTarget.classList.remove("open");
  });

  const sections = document.querySelectorAll("section.block");
  const navLinks = document.querySelectorAll(".nav-inner a");
  window.addEventListener("scroll", () => {
    let current = "";
    sections.forEach(sec => {
      if (window.scrollY >= sec.offsetTop - 90) current = sec.getAttribute("id");
    });
    navLinks.forEach(a => {
      a.classList.toggle("active", a.getAttribute("href") === `#${current}`);
    });
  });

  renderHeaderAndIntro();
  renderHardware();
  renderKPIs();
  renderAbordagens();
  renderBarChart("acc");
  renderEspecies();
  renderExterno();
  renderAnaliseEConclusao();
  renderCategoryTabs();
  applyCategoryFilter(activeCat);
</script>
</body>
</html>
"""


def montar_payload(dados_json: dict, graficos: list, ambiente: str) -> dict:
    hw = dados_json["hardware"]
    cnn = dados_json["cnn_tempo"]
    esp_json = dados_json["cnn_especies"]
    tl = dados_json["tl"]
    ft = dados_json["ft"]
    comp = dados_json["comparativo"]
    ext = dados_json["teste_externo"]

    rotulo_env = ambiente.upper() if ambiente == "linux" else ambiente.capitalize()
    resultados_comp = comp.get("resultados_por_abordagem", {})
    comp_cnn = resultados_comp.get("CNN From Scratch", {}) if isinstance(resultados_comp, dict) else {}

    cnn_melhor_epoca = _extrair_parametro_cnn(cnn, comp_cnn, "melhor_epoca")
    cnn_lr = _extrair_parametro_cnn(cnn, comp_cnn, "learning_rate")
    cnn_batch = _extrair_parametro_cnn(cnn, comp_cnn, "batch_size")

    ft_epocas = ft["epocas_totais"]
    ft_media = ft.get("tempo_medio_por_epoca_segundos")
    if ft_media is None:
        ft_media = round(ft["tempo_total_segundos"] / ft_epocas, 2) if ft_epocas else 0.0

    abordagens = [
        {
            "nome": "CNN From Scratch",
            "modelo": cnn.get("modelo", "CNNClassificadorGatos (3 blocos)"),
            "accVal": cnn["melhor_acuracia_validacao_pct"],
            "melhorEpoca": cnn_melhor_epoca,
            "epocasExec": cnn["epocas_executadas"],
            "lr": str(cnn_lr),
            "batchSize": cnn_batch,
            "tempoSeg": cnn["tempo_total_segundos"],
            "tempoMin": cnn["tempo_total_minutos"],
            "tempoEpoca": cnn["tempo_medio_por_epoca_segundos"],
            "cor": "#1f77b4",
        },
        {
            "nome": "Transfer Learning",
            "modelo": tl.get("modelo", "MobileNetV2 - Transfer Learning"),
            "accVal": tl["melhor_acuracia_validacao_pct"],
            "melhorEpoca": tl["melhor_epoca"],
            "epocasExec": tl["epocas_totais"],
            "lr": str(tl["learning_rate"]),
            "batchSize": tl["batch_size"],
            "tempoSeg": tl["tempo_total_segundos"],
            "tempoMin": tl["tempo_total_minutos"],
            "tempoEpoca": tl["tempo_medio_por_epoca_segundos"],
            "cor": "#ff7f0e",
        },
        {
            "nome": "Fine-Tuning",
            "modelo": ft.get("modelo", "MobileNetV2 - Fine-Tuning"),
            "accVal": ft["melhor_acuracia_validacao_pct"],
            "melhorEpoca": ft["melhor_epoca"],
            "epocasExec": ft_epocas,
            "lr": str(ft["learning_rate"]),
            "batchSize": ft["batch_size"],
            "tempoSeg": ft["tempo_total_segundos"],
            "tempoMin": ft["tempo_total_minutos"],
            "tempoEpoca": ft_media,
            "cor": "#2ca02c",
        },
    ]

    melhor = max(abordagens, key=lambda x: x["accVal"])
    rapido = min(abordagens, key=lambda x: x["tempoMin"])
    ganho = round(melhor["accVal"] - abordagens[0]["accVal"], 2)

    especies_lista = esp_json["especies"]
    tot_t = esp_json.get("total_imagens")
    if tot_t is None:
        tot_t = sum(int(i["suporte"]) for i in especies_lista)
    ok_t = esp_json.get("total_acertos")
    if ok_t is None:
        ok_t = sum(int(i["acertos"]) for i in especies_lista)
    acc_t = esp_json.get("acuracia_teste_pct")
    if acc_t is None:
        acc_t = round((ok_t / tot_t) * 100, 2) if tot_t else 0.0

    kpis = [
        {
            "label": "Melhor Acurácia (Validação)",
            "value": f"{fmt_ptbr(melhor['accVal'], 2)}%",
            "detail": f"{melhor['modelo']} (época {melhor['melhorEpoca']}/{melhor['epocasExec']})",
            "highlight": True,
        },
        {
            "label": "Ganho sobre CNN do Zero",
            "value": f"{fmt_ptbr(ganho, 2, sinal=True)} p.p.",
            "detail": f"De {fmt_ptbr(abordagens[0]['accVal'], 2)}% para {fmt_ptbr(melhor['accVal'], 2)}%",
            "highlight": True,
        },
        {
            "label": "Menor Tempo Total",
            "value": f"{fmt_ptbr(rapido['tempoMin'], 2)} min",
            "detail": f"{rapido['nome']} ({fmt_ptbr(rapido['tempoSeg'], 2)} s)",
            "highlight": False,
        },
        {
            "label": "Acurácia em Teste (CNN)",
            "value": f"{fmt_ptbr(acc_t, 2)}%",
            "detail": f"{fmt_ptbr(ok_t, 0)} acertos em {fmt_ptbr(tot_t, 0)} imagens ({len(especies_lista)} espécies)",
            "highlight": False,
        },
    ]

    externo = []
    for chave, rotulo in [("desenvolvimento", "Desenvolvimento (test)"), ("mundo_real_padronizado", "Mundo Real Padronizado")]:
        if chave not in ext["resultados"] or "inferencias" not in ext["resultados"][chave]:
            raise KeyError(f"Estrutura 'resultados.{chave}.inferencias' ausente no JSON de teste externo.")
        for inf in ext["resultados"][chave]["inferencias"]:
            externo.append({
                "origem": rotulo,
                "arquivo": inf["arquivo"].replace("\\", "/"),
                "real": inf["classe_real"],
                "pred": inf["classe_predita"],
                "conf": inf["confianca_percentual"],
                "comp": inf["classes_compativeis"],
                "acertou": inf["acertou"],
            })

    return {
        "ambiente": ambiente,
        "rotuloAmbiente": rotulo_env,
        "hardware": hw,
        "kpis": kpis,
        "abordagens": abordagens,
        "especiesTesteCNN": especies_lista,
        "testeEspeciesMeta": {
            "total_imagens": tot_t,
            "total_acertos": ok_t,
            "acuracia_teste_pct": acc_t,
        },
        "testeExternoMeta": {
            "dataset_externo": ext["dataset_externo"],
            "seed": ext["seed"],
            "dispositivo": ext["dispositivo"],
            "modelo": ext["modelo"].replace("\\", "/"),
            "indicadores_dev": ext["resultados"]["desenvolvimento"]["indicadores"],
            "indicadores_ext": ext["resultados"]["mundo_real_padronizado"]["indicadores"],
        },
        "testeExterno": externo,
        "graficos": graficos,
    }


def gerar_relatorio(
    base_dir: Path = BASE_DIR,
    ambiente: str | None = None,
    saida_rel: str | None = None,
    embutir_base64: bool = True,
) -> Path:
    env_resolvido = resolver_ambiente(ambiente)
    saida_efetiva = saida_rel if (saida_rel is not None and str(saida_rel).strip()) else caminho_saida_padrao(env_resolvido)
    destino = Path(saida_efetiva) if Path(saida_efetiva).is_absolute() else base_dir / saida_efetiva
    destino.parent.mkdir(parents=True, exist_ok=True)

    rotulo_env = env_resolvido.upper() if env_resolvido == "linux" else env_resolvido.capitalize()
    json_paths = construir_json_paths(base_dir, env_resolvido)
    chart_specs = construir_chart_specs(env_resolvido, rotulo_env)

    dados = carregar_jsons(base_dir, json_paths)
    graficos = resolver_graficos(base_dir, destino, chart_specs, embutir_base64=embutir_base64)
    payload_str = json.dumps(montar_payload(dados, graficos, env_resolvido), ensure_ascii=False, indent=2).replace("</", r"<\/")
    html_final = HTML_TEMPLATE.replace("/*__REPORT_DATA_JSON__*/", payload_str, 1)
    destino.write_text(html_final, encoding="utf-8")
    print(f"Gerado: {destino} | Ambiente: {env_resolvido} | JSONs: {len(dados)} | Gráficos: {len(graficos)}")
    return destino


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera relatório HTML a partir dos JSONs e gráficos locais do ambiente.")
    parser.add_argument(
        "--ambiente",
        choices=AMBIENTES_SUPORTADOS,
        default=None,
        help="Ambiente alvo (windows ou linux). Se omitido, detecta automaticamente pelo sistema operacional.",
    )
    parser.add_argument(
        "--saida",
        default=None,
        help="Caminho relativo à raiz (padrão: relatorios/<ambiente>/relatorio_<ambiente>.html).",
    )
    parser.add_argument(
        "--sem-base64",
        action="store_true",
        help="Usa caminhos relativos sem embutir imagens em Base64.",
    )
    args = parser.parse_args()
    gerar_relatorio(
        BASE_DIR,
        ambiente=args.ambiente,
        saida_rel=args.saida,
        embutir_base64=not args.sem_base64,
    )