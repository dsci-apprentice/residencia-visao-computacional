import argparse
import base64
import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
AMBIENTES = ("linux", "windows")


def caminho_saida_padrao() -> str:
    return "relatorios/comparativo/relatorio_comparativo.html"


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
            "key": f"painel_comparativo_{ambiente}",
            "env": ambiente,
            "cat": "comparativo",
            "titulo": f"[{rotulo_env}] Painel Comparativo Geral (Validação)",
            "desc": f"Acurácia de validação consolidada entre CNN From Scratch, Transfer Learning e Fine-Tuning no ambiente {rotulo_env}.",
            "candidates": [
                f"relatorios/{ambiente}/comparativos/11_painel_comparativo_geral.png",
                f"relatorios/{ambiente}/comparativos/11_painel_comparativo_geral.jpg",
            ],
        },
        {
            "key": f"curvas_cnn_{ambiente}",
            "env": ambiente,
            "cat": "cnn",
            "titulo": f"[{rotulo_env}] CNN From Scratch — Curvas de Perda e Acurácia",
            "desc": "Evolução da perda (Cross-Entropy) e acurácia (%) ao longo das épocas executadas.",
            "candidates": [
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/06_curvas_treinamento.png",
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/06_curvas_treinamento.jpg",
            ],
        },
        {
            "key": f"taxa_erro_cnn_{ambiente}",
            "env": ambiente,
            "cat": "cnn",
            "titulo": f"[{rotulo_env}] CNN From Scratch — Evolução da Taxa de Erro (%)",
            "desc": "Evolução da taxa de erro (%) em treino e validação por época.",
            "candidates": [
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/07_grafico_taxa_erro.png",
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/07_grafico_taxa_erro.jpg",
            ],
        },
        {
            "key": f"matrizes_confusao_{ambiente}",
            "env": ambiente,
            "cat": "cnn",
            "titulo": f"[{rotulo_env}] CNN From Scratch — Matrizes de Confusão (Teste)",
            "desc": "Contagens absolutas e recall normalizado (%) no conjunto de teste.",
            "candidates": [
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/07_matrizes_confusao.png",
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/07_matrizes_confusao.jpg",
            ],
        },
        {
            "key": f"metricas_classe_{ambiente}",
            "env": ambiente,
            "cat": "cnn",
            "titulo": f"[{rotulo_env}] CNN From Scratch — Métricas Detalhadas por Espécie",
            "desc": "Precisão, Recall e F1-Score (%) por espécie no conjunto de teste.",
            "candidates": [
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/07_metricas_por_classe.png",
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/07_metricas_por_classe.jpg",
            ],
        },
        {
            "key": f"teste_externo_fig_{ambiente}",
            "env": ambiente,
            "cat": "cnn",
            "titulo": f"[{rotulo_env}] CNN From Scratch — Teste Externo Padronizado",
            "desc": "Comparação visual de inferência entre amostras de desenvolvimento e dataset externo padronizado.",
            "candidates": [
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/12_comparacao_comportamento_cnn.png",
                f"outputs/{ambiente}/01_cnn_scratch/runs/run_001/12_comparacao_comportamento_cnn.jpg",
            ],
        },
        {
            "key": f"curvas_tl_{ambiente}",
            "env": ambiente,
            "cat": "mobilenet",
            "titulo": f"[{rotulo_env}] MobileNetV2 (Transfer Learning) — Curvas de Aprendizado",
            "desc": "Backbone congelado; evolução da perda e da acurácia de validação.",
            "candidates": [
                f"outputs/{ambiente}/02_transfer_learning/runs/run_001/09_curvas_transfer_learning.png",
                f"outputs/{ambiente}/02_transfer_learning/runs/run_001/09_curvas_transfer_learning.jpg",
            ],
        },
        {
            "key": f"curvas_ft_{ambiente}",
            "env": ambiente,
            "cat": "mobilenet",
            "titulo": f"[{rotulo_env}] MobileNetV2 (Fine-Tuning) — Curvas de Aprendizado",
            "desc": "Descongelamento de features[14:]; evolução da perda e da acurácia de validação.",
            "candidates": [
                f"outputs/{ambiente}/03_fine_tuning/runs/run_001/10_curvas_fine_tuning.png",
                f"outputs/{ambiente}/03_fine_tuning/runs/run_001/10_curvas_fine_tuning.jpg",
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


def carregar_jsons_ambiente(base_dir: Path, json_paths: dict[str, Path]) -> dict:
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
                "env": spec["env"],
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
                "env": spec["env"],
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
                "env": spec["env"],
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


def resumir_ambiente(dados_json: dict, ambiente: str) -> dict:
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

    ft_epocas = ft["epocas_totais"]
    ft_media = ft.get("tempo_medio_por_epoca_segundos")
    if ft_media is None:
        ft_media = round(ft["tempo_total_segundos"] / ft_epocas, 2) if ft_epocas else 0.0

    abordagens = {
        "cnn": {
            "nome": "CNN From Scratch",
            "modelo": cnn.get("modelo", "CNNClassificadorGatos (3 blocos)"),
            "accVal": float(cnn["melhor_acuracia_validacao_pct"]),
            "melhorEpoca": _extrair_parametro_cnn(cnn, comp_cnn, "melhor_epoca"),
            "epocasExec": int(cnn["epocas_executadas"]),
            "lr": str(_extrair_parametro_cnn(cnn, comp_cnn, "learning_rate")),
            "batchSize": _extrair_parametro_cnn(cnn, comp_cnn, "batch_size"),
            "tempoSeg": float(cnn["tempo_total_segundos"]),
            "tempoMin": float(cnn["tempo_total_minutos"]),
            "tempoEpoca": float(cnn["tempo_medio_por_epoca_segundos"]),
        },
        "tl": {
            "nome": "Transfer Learning",
            "modelo": tl.get("modelo", "MobileNetV2 - Transfer Learning"),
            "accVal": float(tl["melhor_acuracia_validacao_pct"]),
            "melhorEpoca": int(tl["melhor_epoca"]),
            "epocasExec": int(tl["epocas_totais"]),
            "lr": str(tl["learning_rate"]),
            "batchSize": int(tl["batch_size"]),
            "tempoSeg": float(tl["tempo_total_segundos"]),
            "tempoMin": float(tl["tempo_total_minutos"]),
            "tempoEpoca": float(tl["tempo_medio_por_epoca_segundos"]),
        },
        "ft": {
            "nome": "Fine-Tuning",
            "modelo": ft.get("modelo", "MobileNetV2 - Fine-Tuning"),
            "accVal": float(ft["melhor_acuracia_validacao_pct"]),
            "melhorEpoca": int(ft["melhor_epoca"]),
            "epocasExec": int(ft_epocas),
            "lr": str(ft["learning_rate"]),
            "batchSize": int(ft["batch_size"]),
            "tempoSeg": float(ft["tempo_total_segundos"]),
            "tempoMin": float(ft["tempo_total_minutos"]),
            "tempoEpoca": float(ft_media),
        },
    }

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

    return {
        "ambiente": ambiente,
        "rotuloAmbiente": rotulo_env,
        "hardware": hw,
        "abordagens": abordagens,
        "especies": especies_lista,
        "testeMeta": {
            "total_imagens": int(tot_t),
            "total_acertos": int(ok_t),
            "acuracia_teste_pct": float(acc_t),
        },
        "externoMeta": {
            "dataset_externo": ext["dataset_externo"],
            "seed": ext["seed"],
            "dispositivo": ext["dispositivo"],
            "modelo": ext["modelo"].replace("\\", "/"),
            "indicadores_dev": ext["resultados"]["desenvolvimento"]["indicadores"],
            "indicadores_ext": ext["resultados"]["mundo_real_padronizado"]["indicadores"],
        },
    }


def montar_payload_comparativo(dados_linux: dict, dados_windows: dict, graficos: list) -> dict:
    res_linux = resumir_ambiente(dados_linux, "linux")
    res_windows = resumir_ambiente(dados_windows, "windows")

    ordem_chaves = [
        ("cnn", "CNN From Scratch"),
        ("tl", "Transfer Learning (MobileNetV2)"),
        ("ft", "Fine-Tuning (MobileNetV2)"),
    ]

    comparacao_abordagens = []
    for chave, rotulo in ordem_chaves:
        al = res_linux["abordagens"][chave]
        aw = res_windows["abordagens"][chave]
        comparacao_abordagens.append({
            "chave": chave,
            "abordagem": rotulo,
            "modelo": aw["modelo"],
            "accLinux": al["accVal"],
            "accWindows": aw["accVal"],
            "deltaAcc": round(aw["accVal"] - al["accVal"], 2),
            "epocaLinux": f"{al['melhorEpoca']}/{al['epocasExec']}",
            "epocaWindows": f"{aw['melhorEpoca']}/{aw['epocasExec']}",
            "tempoMinLinux": al["tempoMin"],
            "tempoMinWindows": aw["tempoMin"],
            "deltaTempoMin": round(aw["tempoMin"] - al["tempoMin"], 2),
            "tempoEpocaLinux": al["tempoEpoca"],
            "tempoEpocaWindows": aw["tempoEpoca"],
            "deltaTempoEpoca": round(aw["tempoEpoca"] - al["tempoEpoca"], 2),
        })

    mapa_esp_linux = {e["especie"]: e for e in res_linux["especies"]}
    mapa_esp_windows = {e["especie"]: e for e in res_windows["especies"]}
    todas_especies = sorted(set(mapa_esp_linux.keys()) | set(mapa_esp_windows.keys()))

    comparacao_especies = []
    for esp in todas_especies:
        el = mapa_esp_linux.get(esp, {})
        ew = mapa_esp_windows.get(esp, {})
        f1_l = float(el.get("f1", 0.0))
        f1_w = float(ew.get("f1", 0.0))
        comparacao_especies.append({
            "especie": esp,
            "suporte": int(ew.get("suporte", el.get("suporte", 0))),
            "precisaoLinux": float(el.get("precisao", 0.0)),
            "recallLinux": float(el.get("recall", 0.0)),
            "f1Linux": f1_l,
            "precisaoWindows": float(ew.get("precisao", 0.0)),
            "recallWindows": float(ew.get("recall", 0.0)),
            "f1Windows": f1_w,
            "deltaF1": round(f1_w - f1_l, 2),
            "confusaoLinux": el.get("confusao", "N/D"),
            "confusaoWindows": ew.get("confusao", "N/D"),
        })

    todas_entradas = [
        ("LINUX", res_linux["abordagens"]["cnn"]),
        ("LINUX", res_linux["abordagens"]["tl"]),
        ("LINUX", res_linux["abordagens"]["ft"]),
        ("Windows", res_windows["abordagens"]["cnn"]),
        ("Windows", res_windows["abordagens"]["tl"]),
        ("Windows", res_windows["abordagens"]["ft"]),
    ]
    melhor_global = max(todas_entradas, key=lambda x: x[1]["accVal"])
    rapido_global = min(todas_entradas, key=lambda x: x[1]["tempoMin"])
    ft_linux = res_linux["abordagens"]["ft"]
    ft_windows = res_windows["abordagens"]["ft"]
    diff_ft_acc = round(ft_windows["accVal"] - ft_linux["accVal"], 2)
    diff_ft_tempo = round(ft_windows["tempoMin"] - ft_linux["tempoMin"], 2)

    kpis = [
        {
            "label": "Melhor Acurácia Global (Validação)",
            "value": f"{fmt_ptbr(melhor_global[1]['accVal'], 2)}%",
            "detail": f"{melhor_global[1]['nome']} ({melhor_global[0]} · época {melhor_global[1]['melhorEpoca']}/{melhor_global[1]['epocasExec']})",
            "highlight": True,
        },
        {
            "label": "Paridade Fine-Tuning (Win vs. Linux)",
            "value": f"{fmt_ptbr(diff_ft_acc, 2, sinal=True)} p.p.",
            "detail": f"Windows {fmt_ptbr(ft_windows['accVal'], 2)}% vs. Linux {fmt_ptbr(ft_linux['accVal'], 2)}%",
            "highlight": True,
        },
        {
            "label": "Menor Tempo Total Global",
            "value": f"{fmt_ptbr(rapido_global[1]['tempoMin'], 2)} min",
            "detail": f"{rapido_global[1]['nome']} ({rapido_global[0]} · {fmt_ptbr(rapido_global[1]['tempoSeg'], 2)} s)",
            "highlight": False,
        },
        {
            "label": "Diferença Tempo Fine-Tuning (W - L)",
            "value": f"{fmt_ptbr(diff_ft_tempo, 2, sinal=True)} min",
            "detail": f"Windows {fmt_ptbr(ft_windows['tempoMin'], 2)} min vs. Linux {fmt_ptbr(ft_linux['tempoMin'], 2)} min",
            "highlight": False,
        },
    ]

    return {
        "kpis": kpis,
        "linux": res_linux,
        "windows": res_windows,
        "comparacaoAbordagens": comparacao_abordagens,
        "comparacaoEspecies": comparacao_especies,
        "graficos": graficos,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Relatório Comparativo Consolidado — Linux vs. Windows | projeto-cnn-gatitos</title>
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
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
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

    .card {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 1.15rem 1.25rem;
      margin-top: 1rem;
    }
    .card h4 { color: var(--primary); font-size: 0.96rem; margin-bottom: 0.55rem; }
    ul.clean-list {
      padding-left: 1.2rem;
      display: flex;
      flex-direction: column;
      gap: 0.45rem;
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

    .bar-chart {
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
      margin: 1rem 0;
    }
    .bar-group {
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
    }
    .bar-group-title {
      font-weight: 700;
      font-size: 0.9rem;
      color: var(--primary);
    }
    .bar-row {
      display: grid;
      grid-template-columns: 110px 1fr 95px;
      align-items: center;
      gap: 0.75rem;
    }
    .bar-label { font-weight: 600; font-size: 0.83rem; color: var(--text-muted); }
    .bar-track {
      background: #e5e9f0;
      height: 18px;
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
      font-size: 0.84rem;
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
      grid-template-columns: 155px 1fr;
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
      <h1>Relatório Comparativo Consolidado — Linux vs. Windows</h1>
      <p class="subtitle">Consolidação definitiva entre ambientes operacionais para CNN From Scratch, Transfer Learning e Fine-Tuning com MobileNetV2</p>
    </div>
    <div class="env-badge" id="envBadge"></div>
  </div>
</header>

<nav class="section-nav" aria-label="Navegação principal">
  <div class="nav-inner">
    <a href="#visao-geral" class="active">1. Visão Geral & Hardware</a>
    <a href="#resultados">2. Resultados Comparativos</a>
    <a href="#analise">3. Análise & Decisões</a>
    <a href="#conclusao">4. Limitações & Delimitações</a>
  </div>
</nav>

<main class="container">

  <section id="visao-geral" class="block">
    <div class="block-header">
      <h2>1. Visão Geral & Hardware Auditado</h2>
      <span class="block-tag">BLOCO 01 · ESCOPO CONSOLIDADO</span>
    </div>

    <p>Este documento consolida os experimentos completos executados nos ambientes <strong>LINUX</strong> e <strong>Windows</strong> para classificação supervisionada de <strong>10 espécies de felinos selvagens</strong>, reunindo em uma única referência as métricas de validação, tempos de execução, desempenho por classe, generalização externa, decisões técnicas definitivas e limitações metodológicas auditadas.</p>

    <div class="overview-split" id="hardwareSplit"></div>
  </section>

  <section id="resultados" class="block">
    <div class="block-header">
      <h2>2. Resultados Comparativos (Linux vs. Windows)</h2>
      <span class="block-tag">BLOCO 02 · MÉTRICAS, TABELAS E VISUALIZAÇÕES</span>
    </div>

    <div class="kpi-grid" id="kpiGrid"></div>

    <h3>2.1. Confronto Direto das Três Abordagens Entre Ambientes</h3>
    <p>Os indicadores abaixo consolidam os JSONs de execução de <code>outputs/linux/</code> e <code>outputs/windows/</code> (<code>run_001</code>) junto aos painéis comparativos de <code>relatorios/</code>.</p>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Abordagem</th>
            <th class="num">Acc Val Linux (%)</th>
            <th class="num">Acc Val Win (%)</th>
            <th class="num">Δ Acc (W - L)</th>
            <th class="num">Melhor Época (L / W)</th>
            <th class="num">Tempo Linux (min)</th>
            <th class="num">Tempo Win (min)</th>
            <th class="num">Δ Tempo (W - L)</th>
            <th class="num">s/Época (L / W)</th>
          </tr>
        </thead>
        <tbody id="tbodyAbordagens"></tbody>
      </table>
    </div>

    <div class="card">
      <h4>Comparativo Visual Dinâmico — Linux vs. Windows por Abordagem</h4>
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
            <th class="num" data-col="suporte">Amostras (n)</th>
            <th class="num" data-col="f1Linux">F1 Linux (%)</th>
            <th class="num" data-col="f1Windows">F1 Win (%)</th>
            <th class="num" data-col="deltaF1">Δ F1 (W - L)</th>
            <th data-col="confusaoLinux">Confusão Principal (Linux)</th>
            <th data-col="confusaoWindows">Confusão Principal (Windows)</th>
          </tr>
        </thead>
        <tbody id="tbodyEspecies"></tbody>
      </table>
    </div>

    <h3>2.3. Síntese de Generalização Externa — CNN From Scratch</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Ambiente</th>
            <th>Dataset Externo</th>
            <th class="num">Acc Desenvolvimento (%)</th>
            <th class="num">Conf. Média Dev (%)</th>
            <th class="num">Acc Externo Compatível (%)</th>
            <th class="num">Conf. Média Ext (%)</th>
          </tr>
        </thead>
        <tbody id="tbodyExternoResumo"></tbody>
      </table>
    </div>

    <h3>2.4. Evidências Visuais Consolidadas (Linux e Windows)</h3>
    <p>Selecione uma categoria experimental nas abas abaixo para inspecionar os gráficos embutidos de ambos os ambientes ou clique sobre qualquer figura para ampliá-la.</p>

    <div class="tabs" role="tablist" id="categoryTabs"></div>
    <div class="tab-meta" id="tabMeta"></div>
    <div class="carousel-shell">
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
      <h2>3. Análise Técnica & Decisões Definitivas</h2>
      <span class="block-tag">BLOCO 03 · SÍNTESE EXECUTIVA E JUSTIFICATIVAS</span>
    </div>

    <div class="analysis-stack" id="analysisStack"></div>
  </section>

  <section id="conclusao" class="block">
    <div class="block-header">
      <h2>4. Limitações Técnicas & Delimitações Metodológicas</h2>
      <span class="block-tag">BLOCO 04 · FECHAMENTO TÉCNICO</span>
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
      label: "Painéis Comparativos",
      desc: () => "Painéis comparativos gerais de acurácia de validação entre as três arquiteturas nos ambientes LINUX e Windows."
    },
    {
      cat: "mobilenet",
      label: "MobileNetV2 (TL & FT)",
      desc: () => "Curvas de aprendizado de Transfer Learning e Fine-Tuning com MobileNetV2 nos ambientes LINUX e Windows."
    },
    {
      cat: "cnn",
      label: "CNN From Scratch & Teste Externo",
      desc: () => "Curvas de treino, taxa de erro, matrizes de confusão, métricas por espécie e teste externo da CNN nos dois ambientes."
    }
  ];

  let activeCat = CAT_CONFIG[0].cat;
  let slideIndex = 0;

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

  function renderHeaderAndHardware() {
    const hwL = DATA.linux.hardware;
    const hwW = DATA.windows.hardware;
    document.getElementById("envBadge").textContent =
      `LINUX (${hwL.cpus_disponiveis} CPUs · PyTorch ${hwL.versao_pytorch}) vs. Windows (${hwW.cpus_disponiveis} CPUs · PyTorch ${hwW.versao_pytorch})`;

    const cards = [DATA.linux, DATA.windows].map(envObj => {
      const hw = envObj.hardware;
      const gpuTxt = hw.cuda_disponivel ? `${hw.gpu_nome} (CUDA ativo)` : `${hw.gpu_nome || "CPU"} (cuda_disponivel = false)`;
      return `
        <div class="overview-panel">
          <h3>Ambiente ${envObj.rotuloAmbiente}</h3>
          <dl class="spec-list">
            <div class="spec-row"><dt>Sistema Operacional</dt><dd>${hw.sistema_operacional} ${hw.versao_so} (<code>${hw.arquitetura}</code>)</dd></div>
            <div class="spec-row"><dt>Processador</dt><dd><code>${hw.processador}</code> (${formatPtBr(hw.cpus_disponiveis, 0)} CPUs)</dd></div>
            <div class="spec-row"><dt>Framework / Aceleração</dt><dd>PyTorch <code>${hw.versao_pytorch}</code> · ${gpuTxt}</dd></div>
            <div class="spec-row"><dt>Teste CNN (Split test)</dt><dd><strong>${formatPtBr(envObj.testeMeta.acuracia_teste_pct, 2)}%</strong> (${formatPtBr(envObj.testeMeta.total_acertos, 0)}/${formatPtBr(envObj.testeMeta.total_imagens, 0)} acertos)</dd></div>
          </dl>
        </div>
      `;
    });
    document.getElementById("hardwareSplit").innerHTML = cards.join("");
  }

  function renderKPIs() {
    document.getElementById("kpiGrid").innerHTML = DATA.kpis.map(k => `
      <div class="kpi-card ${k.highlight ? "highlight" : ""}">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value">${k.value}</div>
        <div class="kpi-detail">${k.detail}</div>
      </div>
    `).join("");
  }

  function renderAbordagens() {
    document.getElementById("tbodyAbordagens").innerHTML = DATA.comparacaoAbordagens.map(r => `
      <tr>
        <td><strong>${r.abordagem}</strong></td>
        <td class="num">${formatPtBr(r.accLinux, 2)}%</td>
        <td class="num">${formatPtBr(r.accWindows, 2)}%</td>
        <td class="num"><strong>${formatPtBr(r.deltaAcc, 2, true)} p.p.</strong></td>
        <td class="num">${r.epocaLinux} · ${r.epocaWindows}</td>
        <td class="num">${formatPtBr(r.tempoMinLinux, 2)}</td>
        <td class="num">${formatPtBr(r.tempoMinWindows, 2)}</td>
        <td class="num"><strong>${formatPtBr(r.deltaTempoMin, 2, true)} min</strong></td>
        <td class="num">${formatPtBr(r.tempoEpocaLinux, 2)} · ${formatPtBr(r.tempoEpocaWindows, 2)}</td>
      </tr>
    `).join("");
  }

  function renderBarChart(mode = "acc") {
    const configs = {
      acc: {
        linuxKey: "accLinux",
        winKey: "accWindows",
        max: 100,
        suffix: "%"
      },
      tempo_total: {
        linuxKey: "tempoMinLinux",
        winKey: "tempoMinWindows",
        max: Math.max(30, ...DATA.comparacaoAbordagens.flatMap(r => [r.tempoMinLinux, r.tempoMinWindows])),
        suffix: " min"
      },
      tempo_epoca: {
        linuxKey: "tempoEpocaLinux",
        winKey: "tempoEpocaWindows",
        max: Math.max(180, ...DATA.comparacaoAbordagens.flatMap(r => [r.tempoEpocaLinux, r.tempoEpocaWindows])),
        suffix: " s"
      }
    };
    const cfg = configs[mode];
    document.getElementById("dynamicBarChart").innerHTML = DATA.comparacaoAbordagens.map(r => {
      const vL = Number(r[cfg.linuxKey] || 0);
      const vW = Number(r[cfg.winKey] || 0);
      const pL = Math.min(100, (vL / cfg.max) * 100);
      const pW = Math.min(100, (vW / cfg.max) * 100);
      return `
        <div class="bar-group">
          <div class="bar-group-title">${r.abordagem}</div>
          <div class="bar-row">
            <div class="bar-label">LINUX</div>
            <div class="bar-track"><div class="bar-fill" style="width:${pL.toFixed(1)}%; background:#1f77b4;"></div></div>
            <div class="bar-val">${formatPtBr(vL, 2)}${cfg.suffix}</div>
          </div>
          <div class="bar-row">
            <div class="bar-label">Windows</div>
            <div class="bar-track"><div class="bar-fill" style="width:${pW.toFixed(1)}%; background:#0f766e;"></div></div>
            <div class="bar-val">${formatPtBr(vW, 2)}${cfg.suffix}</div>
          </div>
        </div>
      `;
    }).join("");
  }

  let sortCol = "f1Windows";
  let sortAsc = false;

  function renderEspecies() {
    document.getElementById("descEspecies").innerHTML =
      `Comparação lado a lado do F1-Score (%) e das principais confusões observadas no conjunto de teste (<code>dados_reorganizados/test</code>) para a CNN From Scratch nos ambientes <strong>LINUX</strong> (${formatPtBr(DATA.linux.testeMeta.acuracia_teste_pct, 2)}%) e <strong>Windows</strong> (${formatPtBr(DATA.windows.testeMeta.acuracia_teste_pct, 2)}%).`;

    const query = document.getElementById("filtroEspecie").value.trim().toLowerCase();
    const rows = DATA.comparacaoEspecies
      .filter(r =>
        r.especie.toLowerCase().includes(query) ||
        r.confusaoLinux.toLowerCase().includes(query) ||
        r.confusaoWindows.toLowerCase().includes(query)
      )
      .sort((a, b) => {
        const v1 = a[sortCol], v2 = b[sortCol];
        if (typeof v1 === "number") return sortAsc ? v1 - v2 : v2 - v1;
        return sortAsc ? String(v1).localeCompare(String(v2)) : String(v2).localeCompare(String(v1));
      });

    document.getElementById("tbodyEspecies").innerHTML = rows.map(r => `
      <tr>
        <td><strong>${r.especie}</strong></td>
        <td class="num">${r.suporte}</td>
        <td class="num">${formatPtBr(r.f1Linux, 1)}%</td>
        <td class="num">${formatPtBr(r.f1Windows, 1)}%</td>
        <td class="num"><strong>${formatPtBr(r.deltaF1, 1, true)} p.p.</strong></td>
        <td>${r.confusaoLinux}</td>
        <td>${r.confusaoWindows}</td>
      </tr>
    `).join("");
  }

  function renderExternoResumo() {
    const linhas = [DATA.linux, DATA.windows].map(envObj => {
      const m = envObj.externoMeta;
      const dev = m.indicadores_dev;
      const ext = m.indicadores_ext;
      return `
        <tr>
          <td><strong>${envObj.rotuloAmbiente}</strong></td>
          <td><code>${m.dataset_externo}</code> (<code>seed=${m.seed}</code>)</td>
          <td class="num">${formatPtBr(dev.acuracia_percentual, 2)}%</td>
          <td class="num">${formatPtBr(dev.confianca_media_percentual, 2)}%</td>
          <td class="num"><strong>${formatPtBr(ext.acuracia_percentual, 2)}%</strong></td>
          <td class="num">${formatPtBr(ext.confianca_media_percentual, 2)}%</td>
        </tr>
      `;
    });
    document.getElementById("tbodyExternoResumo").innerHTML = linhas.join("");
  }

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
        activeCat = btn.getAttribute("data-cat");
        slideIndex = 0;
        renderCarouselSlide();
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
    document.getElementById("tabMeta").innerHTML = `<strong>${items.length} figuras na categoria:</strong> ${desc}`;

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
        aria-label="Ir para figura ${idx + 1}"
      >${idx + 1}</button>
    `).join("");

    dotsEl.querySelectorAll(".carousel-dot").forEach(btn => {
      btn.addEventListener("click", () => {
        slideIndex = Number(btn.getAttribute("data-slide"));
        renderCarouselSlide();
      });
    });
  }

  function renderAnaliseEConclusao() {
    const cnnComp = DATA.comparacaoAbordagens[0];
    const tlComp = DATA.comparacaoAbordagens[1];
    const ftComp = DATA.comparacaoAbordagens[2];

    document.getElementById("analysisStack").innerHTML = `
      <article class="analysis-item">
        <h3>3.1. Decisão Definitiva de Arquitetura: MobileNetV2 com Fine-Tuning</h3>
        <p>Em ambos os ambientes operacionais, <strong>MobileNetV2 com Fine-Tuning</strong> (<code>features[14:]</code> descongeladas, <code>lr = 0.0001</code>) alcançou o melhor desempenho de validação: <strong>${formatPtBr(ftComp.accLinux, 2)}%</strong> no LINUX e <strong>${formatPtBr(ftComp.accWindows, 2)}%</strong> no Windows (diferença de <code>${formatPtBr(ftComp.deltaAcc, 2, true)} p.p.</code>), superando a CNN treinada do zero (<code>${formatPtBr(cnnComp.accLinux, 2)}%</code> no LINUX e <code>${formatPtBr(cnnComp.accWindows, 2)}%</code> no Windows) em mais de 24 pontos percentuais.</p>
        <p><strong>Justificativa técnica:</strong> As representações hierárquicas pré-treinadas no ImageNet combinadas ao ajuste fino das camadas profundas permitem discriminar padrões sutis de pelagem e morfologia facial entre as 10 espécies com alta estabilidade entre plataformas.</p>
      </article>

      <article class="analysis-item">
        <h3>3.2. Decisão de Compromisso Custo-Benefício: Transfer Learning vs. Fine-Tuning</h3>
        <p>O <strong>Transfer Learning</strong> (backbone integralmente congelado) apresentou o menor tempo total de treinamento tanto no LINUX (<strong>${formatPtBr(tlComp.tempoMinLinux, 2)} min</strong>, <code>${formatPtBr(tlComp.accLinux, 2)}%</code>) quanto no Windows (<strong>${formatPtBr(tlComp.tempoMinWindows, 2)} min</strong>, <code>${formatPtBr(tlComp.accWindows, 2)}%</code>).</p>
        <p><strong>Justificativa técnica:</strong> Quando a prioridade é re-treinamento rápido em CPU ou iteração exploratória, Transfer Learning entrega ~88%–90% de acurácia em uma fração do tempo; para o modelo definitivo de entrega, o Fine-Tuning justifica o custo adicional pelo ganho consistente de acurácia.</p>
      </article>

      <article class="analysis-item">
        <h3>3.3. Reprodutibilidade Multiplataforma e Isolamento de Ambientes</h3>
        <p>A comparação entre LINUX e Windows confirma que o pipeline determinístico (<code>seed = 42</code>, particionamento estratificado 80/10/10 e normalização padronizada) reproduz a mesma hierarquia de desempenho entre as arquiteturas, variando apenas nos tempos de execução conforme o escalonamento de CPU e versão do runtime PyTorch de cada sistema.</p>
        <p><strong>Decisão operacional:</strong> Manter ambientes virtuais estritamente separados por sistema operacional (<code>.venv</code> no Linux e <code>venv</code> no Windows, ambos ignorados no Git) e consolidar a documentação final via <code>scripts_documentacao/gerar_relatorio_comparativo.py</code>.</p>
      </article>
    `;

    document.getElementById("conclusaoSplit").innerHTML = `
      <div class="overview-panel">
        <h3>Limitações Técnicas Identificadas</h3>
        <ul class="clean-list">
          <li><strong>Avaliação completa em <code>test</code> restrita à CNN de referência:</strong> As métricas detalhadas por classe no split <code>test</code> (<code>07_avaliar_modelo.py</code>) foram auditadas para a CNN From Scratch, enquanto a comparação entre as três arquiteturas utiliza o split estratificado de validação.</li>
          <li><strong>Critério literal de rótulos no teste externo:</strong> Em <code>12_teste_externo_cnn.py</code>, amostras rotuladas como <code>cougar</code> preditas como <code>PUMA</code> são marcadas como incompatíveis na comparação literal de strings, apesar de designarem a mesma espécie biológica (<em>Puma concolor</em>).</li>
          <li><strong>Execução exclusivamente em CPU:</strong> Todos os tempos auditados refletem processamento em CPU sem aceleração CUDA, o que eleva o tempo por época no Fine-Tuning.</li>
        </ul>
      </div>

      <div class="overview-panel">
        <h3>Delimitações Metodológicas do Escopo</h3>
        <dl class="spec-list">
          <div class="spec-row">
            <dt>Particionamento</dt>
            <dd>Divisão estratificada fixa em <code>80% treino / 10% validação / 10% teste</code> com <code>seed = 42</code> e balanceamento por <em>data augmentation</em> até 1.000 imagens/classe no treino.</dd>
          </div>
          <div class="spec-row">
            <dt>Resolução e Entrada</dt>
            <dd>Todas as arquiteturas operam sobre tensores RGB normalizados em <code>128 × 128 px</code> com estatísticas ImageNet.</dd>
          </div>
          <div class="spec-row">
            <dt>Rastreabilidade</dt>
            <dd>Os resultados consolidados refletem integralmente os artefatos persistidos em <code>outputs/linux/</code>, <code>outputs/windows/</code> e <code>relatorios/</code> (<code>run_001</code>).</dd>
          </div>
        </dl>
      </div>
    `;

    document.getElementById("regenCallout").innerHTML =
      `<strong>Regeneração Reprodutível:</strong> Este documento HTML autossuficiente foi gerado por <code>scripts_documentacao/gerar_relatorio_comparativo.py</code> a partir dos JSONs e gráficos reais de <code>outputs/linux/</code>, <code>outputs/windows/</code>, <code>relatorios/linux/</code> e <code>relatorios/windows/</code>. Para atualizar, execute <code>.\\venv\\Scripts\\python.exe scripts_documentacao/gerar_relatorio_comparativo.py</code> na raiz do projeto.`;

    document.getElementById("docFooter").innerHTML = `
      <span>projeto-cnn-gatitos · Relatório Comparativo Consolidado (Linux vs. Windows)</span>
      <span>Saída padrão: <code>relatorios/comparativo/relatorio_comparativo.html</code></span>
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
        Arquivo visual esperado em:<br/><code>${origin}</code>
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
      else { sortCol = col; sortAsc = (col === "especie" || col === "confusaoLinux" || col === "confusaoWindows"); }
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

  renderHeaderAndHardware();
  renderKPIs();
  renderAbordagens();
  renderBarChart("acc");
  renderEspecies();
  renderExternoResumo();
  renderAnaliseEConclusao();
  renderCategoryTabs();
  renderCarouselSlide();
</script>
</body>
</html>
"""


def gerar_relatorio_comparativo(
    base_dir: Path = BASE_DIR,
    saida_rel: str | None = None,
    embutir_base64: bool = True,
) -> Path:
    saida_efetiva = saida_rel if (saida_rel is not None and str(saida_rel).strip()) else caminho_saida_padrao()
    destino = Path(saida_efetiva) if Path(saida_efetiva).is_absolute() else base_dir / saida_efetiva
    destino.parent.mkdir(parents=True, exist_ok=True)

    dados_linux = carregar_jsons_ambiente(base_dir, construir_json_paths(base_dir, "linux"))
    dados_windows = carregar_jsons_ambiente(base_dir, construir_json_paths(base_dir, "windows"))

    chart_specs = (
        construir_chart_specs("linux", "LINUX")
        + construir_chart_specs("windows", "Windows")
    )
    graficos = resolver_graficos(base_dir, destino, chart_specs, embutir_base64=embutir_base64)
    payload = montar_payload_comparativo(dados_linux, dados_windows, graficos)
    payload_str = json.dumps(payload, ensure_ascii=False, indent=2).replace("</", r"<\/")

    html_final = HTML_TEMPLATE.replace("/*__REPORT_DATA_JSON__*/", payload_str, 1)
    destino.write_text(html_final, encoding="utf-8")
    print(f"Gerado: {destino} | Ambientes: linux, windows | Gráficos: {len(graficos)}")
    return destino


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Gera relatório comparativo HTML consolidado (Linux vs. Windows) a partir dos JSONs e gráficos locais."
    )
    parser.add_argument(
        "--saida",
        default=None,
        help="Caminho relativo à raiz (padrão: relatorios/comparativo/relatorio_comparativo.html).",
    )
    parser.add_argument(
        "--sem-base64",
        action="store_true",
        help="Usa caminhos relativos sem embutir imagens em Base64.",
    )
    args = parser.parse_args()
    gerar_relatorio_comparativo(
        BASE_DIR,
        saida_rel=args.saida,
        embutir_base64=not args.sem_base64,
    )