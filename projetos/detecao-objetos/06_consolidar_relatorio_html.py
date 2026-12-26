from __future__ import annotations
import argparse
import html
import json
from pathlib import Path
from typing import Any

DIR_BASELINE = Path("runs/baseline")

def ler_json(path: Path) -> dict[str, Any]:
    # lê o json da etapa 05 em utf-8
    return json.loads(path.read_text(encoding="utf-8"))

def svg_barras_metricas(modelos: dict[str, Any]) -> str:
    # plota precision, recall e f1 por modelo em svg
    if not modelos:
        return "<p class='muted'>Sem métricas oficiais 1:1 para exibir neste split.</p>"

    nomes = list(modelos.keys())
    metricas = ("precision", "recall", "f1")
    cores = {"yolo26": "#3498db", "rfdetr": "#f39c12"}
    w, h, pad_l, pad_b, pad_t = 520, 230, 48, 36, 26
    plot_w, plot_h = w - pad_l - 20, h - pad_b - pad_t
    group_w = plot_w / len(metricas)
    bar_w = min(44, (group_w * 0.72) / max(1, len(nomes)))

    partes = [
        f"<svg viewBox='0 0 {w} {h}' class='chart' role='img' aria-label='Precision, Recall e F1'>",
        f"<line x1='{pad_l}' y1='{pad_t}' x2='{pad_l}' y2='{pad_t + plot_h}' stroke='#556278'/>",
        f"<line x1='{pad_l}' y1='{pad_t + plot_h}' x2='{w - 16}' y2='{pad_t + plot_h}' stroke='#556278'/>",
    ]
    for g in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + plot_h * (1.0 - g)
        partes.append(f"<line x1='{pad_l}' y1='{y:.1f}' x2='{w - 16}' y2='{y:.1f}' stroke='#2a2f3a' stroke-dasharray='3,3'/>")
        partes.append(f"<text x='{pad_l - 8}' y='{y + 4:.1f}' text-anchor='end' class='axis'>{g:.2f}</text>")

    for gi, m_key in enumerate(metricas):
        gx = pad_l + gi * group_w + group_w * 0.14
        for mi, mod in enumerate(nomes):
            val = float(modelos[mod].get(m_key, 0.0))
            bh = plot_h * max(0.0, min(1.0, val))
            x = gx + mi * (bar_w + 6)
            y = pad_t + plot_h - bh
            cor = cores.get(mod, "#95a5a6")
            tip = html.escape(f"{mod} | {m_key}: {val:.4f}")
            partes.append(
                f"<rect class='bar' data-tip='{tip}' x='{x:.1f}' y='{y:.1f}' "
                f"width='{bar_w:.1f}' height='{bh:.1f}' rx='3' fill='{cor}'/>"
            )
            partes.append(f"<text x='{x + bar_w / 2:.1f}' y='{y - 5:.1f}' text-anchor='middle' class='val'>{val:.2f}</text>")
        cx = pad_l + gi * group_w + group_w / 2
        partes.append(f"<text x='{cx:.1f}' y='{h - 10}' text-anchor='middle' class='label'>{m_key.upper()}</text>")

    partes.append("</svg>")
    return "\n".join(partes)

def svg_barras_tpfpfn(modelos: dict[str, Any]) -> str:
    # plota tp, fp e fn agregados por modelo em svg
    if not modelos:
        return "<p class='muted'>Sem contagens TP/FP/FN disponíveis.</p>"

    nomes = list(modelos.keys())
    chaves = ("tp", "fp", "fn")
    cores = {"yolo26": "#3498db", "rfdetr": "#f39c12"}
    vmax = max(1, max((int(modelos[m].get(k, 0)) for m in nomes for k in chaves), default=1))
    w, h, pad_l, pad_b, pad_t = 520, 230, 58, 36, 26
    plot_w, plot_h = w - pad_l - 20, h - pad_b - pad_t
    group_w = plot_w / len(chaves)
    bar_w = min(44, (group_w * 0.72) / max(1, len(nomes)))

    partes = [
        f"<svg viewBox='0 0 {w} {h}' class='chart' role='img' aria-label='TP, FP e FN'>",
        f"<line x1='{pad_l}' y1='{pad_t}' x2='{pad_l}' y2='{pad_t + plot_h}' stroke='#556278'/>",
        f"<line x1='{pad_l}' y1='{pad_t + plot_h}' x2='{w - 16}' y2='{pad_t + plot_h}' stroke='#556278'/>",
    ]
    for gi, key in enumerate(chaves):
        gx = pad_l + gi * group_w + group_w * 0.14
        for mi, mod in enumerate(nomes):
            val = int(modelos[mod].get(key, 0))
            bh = plot_h * (val / vmax)
            x = gx + mi * (bar_w + 6)
            y = pad_t + plot_h - bh
            cor = cores.get(mod, "#95a5a6")
            tip = html.escape(f"{mod} | {key.upper()}: {val}")
            partes.append(
                f"<rect class='bar' data-tip='{tip}' x='{x:.1f}' y='{y:.1f}' "
                f"width='{bar_w:.1f}' height='{bh:.1f}' rx='3' fill='{cor}'/>"
            )
            partes.append(f"<text x='{x + bar_w / 2:.1f}' y='{y - 5:.1f}' text-anchor='middle' class='val'>{val}</text>")
        cx = pad_l + gi * group_w + group_w / 2
        partes.append(f"<text x='{cx:.1f}' y='{h - 10}' text-anchor='middle' class='label'>{key.upper()}</text>")
    partes.append("</svg>")
    return "\n".join(partes)

def svg_contagem_casos(casos: list[dict[str, Any]]) -> str:
    # compara gt (yolo_tp + yolo_fn) com contagens dos modelos por caso
    if not casos:
        return "<p class='muted'>Nenhum caso em top_casos.</p>"
    vmax = max(
        1,
        max(
            (
                max(
                    int(c.get("y_cnt", 0)),
                    int(c.get("r_cnt", 0)),
                    int((c.get("yolo_tp") or 0) + (c.get("yolo_fn") or 0)),
                )
                for c in casos
            ),
            default=1,
        ),
    )
    w, h, pad_l, pad_b, pad_t = 920, 270, 52, 54, 26
    plot_w, plot_h = w - pad_l - 20, h - pad_b - pad_t
    group_w = plot_w / len(casos)
    bar_w = min(22, (group_w * 0.72) / 3)

    partes = [
        f"<svg viewBox='0 0 {w} {h}' class='chart wide' role='img' aria-label='Contagem por caso'>",
        f"<line x1='{pad_l}' y1='{pad_t}' x2='{pad_l}' y2='{pad_t + plot_h}' stroke='#556278'/>",
        f"<line x1='{pad_l}' y1='{pad_t + plot_h}' x2='{w - 16}' y2='{pad_t + plot_h}' stroke='#556278'/>",
    ]
    for i, c in enumerate(casos):
        img_id = str(c.get("image_id", f"#{i+1}"))
        gt_val = int((c.get("yolo_tp") or 0) + (c.get("yolo_fn") or 0))
        serie = [
            ("GT (yolo_tp+yolo_fn)", gt_val, "#2ecc71"),
            ("YOLO26", int(c.get("y_cnt", 0)), "#3498db"),
            ("RF-DETR", int(c.get("r_cnt", 0)), "#f39c12"),
        ]
        gx = pad_l + i * group_w + group_w * 0.14
        for si, (rotulo, val, cor) in enumerate(serie):
            bh = plot_h * (val / vmax)
            x = gx + si * (bar_w + 3)
            y = pad_t + plot_h - bh
            tip = html.escape(f"{img_id} | {rotulo}: {val}")
            partes.append(
                f"<rect class='bar' data-tip='{tip}' x='{x:.1f}' y='{y:.1f}' "
                f"width='{bar_w:.1f}' height='{bh:.1f}' rx='2' fill='{cor}'/>"
            )
            partes.append(f"<text x='{x + bar_w / 2:.1f}' y='{y - 4:.1f}' text-anchor='middle' class='val'>{val}</text>")
        cx = pad_l + i * group_w + group_w / 2
        label = html.escape(img_id.split("/")[-1])
        partes.append(f"<text x='{cx:.1f}' y='{h - 28}' text-anchor='middle' class='label'>{label}</text>")
    partes.append("</svg>")
    return "\n".join(partes)

def takeaway_html(texto: str) -> str:
    # renderiza faixa curta de leitura de p&d para cada seção
    return f"<p class='takeaway'><strong>Takeaway:</strong> {texto}</p>"

def tabela_sintese_html(modelos: dict[str, Any], casos: list[dict[str, Any]]) -> str:
    # monta tabela síntese comparativa a partir do json da etapa 05
    if not modelos:
        return "<p class='muted'>Sem métricas oficiais 1:1 para síntese comparativa.</p>"
    y = modelos.get("yolo26", {})
    r = modelos.get("rfdetr", {})
    y_sum = sum(int(c.get("y_cnt", 0)) for c in casos)
    r_sum = sum(int(c.get("r_cnt", 0)) for c in casos)
    linhas = [
        ("Precision", f"{float(y.get('precision', 0)):.2f}", f"{float(r.get('precision', 0)):.2f}", "YOLO26 mais conservador"),
        ("Recall", f"{float(y.get('recall', 0)):.2f}", f"{float(r.get('recall', 0)):.2f}", "RF-DETR com maior cobertura"),
        ("F1", f"{float(y.get('f1', 0)):.2f}", f"{float(r.get('f1', 0)):.2f}", "RF-DETR à frente no 1:1"),
        ("TP / FP / FN", f"{y.get('tp', 0)} / {y.get('fp', 0)} / {y.get('fn', 0)}", f"{r.get('tp', 0)} / {r.get('fp', 0)} / {r.get('fn', 0)}", "FN domina nos dois modelos"),
        ("Soma nos top casos", str(y_sum), str(r_sum), "RF-DETR emite mais caixas"),
    ]
    trs = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{html.escape(yv)}</td><td>{html.escape(rv)}</td><td>{html.escape(obs)}</td></tr>"
        for k, yv, rv, obs in linhas
    )
    return (
        "<table><thead><tr><th>Dimensão</th><th>YOLO26</th><th>RF-DETR</th><th>Leitura</th></tr></thead>"
        f"<tbody>{trs}</tbody></table>"
    )

def conclusao_html(modelos: dict[str, Any], casos: list[dict[str, Any]], gt_ok: bool, split: str) -> str:
    # gera síntese conclusiva automática a partir das métricas do json
    if not gt_ok or not modelos:
        return (
            f"<p>No split <code>{html.escape(split)}</code> não há GT oficial elegível para conclusões de acurácia; "
            "a inspeção fica restrita à consistência visual e à divergência entre modelos.</p>"
        )
    y = modelos.get("yolo26", {})
    r = modelos.get("rfdetr", {})
    if y and r:
        maior_div = ""
        if casos:
            alvo = max(casos, key=lambda c: abs(int(c.get("r_cnt", 0)) - int(c.get("y_cnt", 0))))
            maior_div = (
                f" A maior divergência de contagem nos casos priorizados ocorreu em "
                f"<code>{html.escape(str(alvo.get('image_id', '')))}</code> "
                f"(YOLO26={alvo.get('y_cnt', 0)} vs. RF-DETR={alvo.get('r_cnt', 0)})."
            )
        return (
            f"<p>Em avaliação <strong>zero-shot</strong> no split <code>{html.escape(split)}</code>, "
            f"o <strong>RF-DETR</strong> supera o <strong>YOLO26</strong> em cobertura e F1 "
            f"(Recall <strong>{float(r.get('recall', 0)):.2f}</strong> vs. <strong>{float(y.get('recall', 0)):.2f}</strong>; "
            f"F1 <strong>{float(r.get('f1', 0)):.2f}</strong> vs. <strong>{float(y.get('f1', 0)):.2f}</strong>), "
            f"mas aceita mais falsos positivos "
            f"(FP <strong>{r.get('fp', 0)}</strong> vs. <strong>{y.get('fp', 0)}</strong>; "
            f"Precision <strong>{float(r.get('precision', 0)):.2f}</strong> vs. <strong>{float(y.get('precision', 0)):.2f}</strong>).</p>"
            f"<p>O gargalo dominante para ambos continua sendo o <strong>FN</strong> "
            f"(RF-DETR <strong>{r.get('fn', 0)}</strong> vs. YOLO26 <strong>{y.get('fn', 0)}</strong>) "
            f"em cenas densas, o que indica necessidade de ajuste de limiar ou <em>fine-tuning</em> antes de uso em produção.{maior_div}</p>"
        )
    return "<p>Métricas parciais disponíveis; consulte a tabela síntese e o painel visual para a leitura final.</p>"

def obs_html(resumo: dict[str, Any], json_path: Path) -> str:
    # monta observações preenchidas automaticamente sem lista vazia de avisos
    thr = resumo.get("thresholds", {})
    score_min = html.escape(str(thr.get("score_min", "-")))
    iou_th = html.escape(str(thr.get("iou_thresh", "-")))
    avisos = [str(a).strip() for a in resumo.get("avisos_tecnicos", []) if str(a).strip()]
    base = (
        f"<strong>Obs:</strong> Métricas 1:1 calculadas com <code>score_min={score_min}</code> e "
        f"<code>iou_thresh={iou_th}</code> (complementares ao AP/mAP COCO oficial); "
        f"no gráfico 2, <code>GT</code> corresponde a <code>yolo_tp + yolo_fn</code>; "
        f"fonte: <code>{html.escape(json_path.name)}</code>."
    )
    if avisos:
        extras = " • ".join(html.escape(a) for a in avisos)
        return f"<p class='muted' style='margin:10px 0 0;'>{base} Detalhes técnicos: {extras}</p>"
    return f"<p class='muted' style='margin:10px 0 0;'>{base}</p>"

def gerar_html(resumo: dict[str, Any], json_path: Path) -> str:
    # monta html autocontido com svg, takeaways, síntese, conclusão e tabela
    split_raw = str(resumo.get("split") or "val")
    split = html.escape(split_raw)
    thr = resumo.get("thresholds", {})
    score_min = html.escape(str(thr.get("score_min", "-")))
    iou_th = html.escape(str(thr.get("iou_thresh", "-")))
    cob = resumo.get("cobertura", {})
    inc = resumo.get("inconsistencias", {})
    oficiais = resumo.get("resultados_oficiais", {})
    gt_ok = bool(oficiais.get("benchmark_oficial", False))
    modelos = oficiais.get("modelos", {})
    casos = resumo.get("top_casos", [])
    painel_raw = resumo.get("painel_png")

    # mantém referência relativa ao arquivo de saída
    painel_html = (
        f"<img src='{html.escape(Path(painel_raw).name)}' alt='Painel de erros ({split})' class='panel'/>"
        if painel_raw
        else "<p class='muted'>Nenhum painel PNG foi gerado para esta execução.</p>"
    )

    categorias = sorted({str(c.get("cat", "")) for c in casos if c.get("cat")})
    mostrar_cat = len(categorias) > 1
    opcoes_cat = "".join(f"<option value='{html.escape(cat)}'>{html.escape(cat)}</option>" for cat in categorias)

    # calcula colunas dinâmicas para manter ordenação alinhada quando há só 1 categoria
    headers: list[tuple[str, int | None]] = [("#", 0), ("Imagem", 1)]
    if mostrar_cat:
        headers.append(("Categoria", 2))
    headers.extend([
        ("Y (cnt)", 3 if mostrar_cat else 2),
        ("Y FP/FN", None),
        ("R (cnt)", 5 if mostrar_cat else 4),
        ("R FP/FN", None),
        ("Prioridade", 7 if mostrar_cat else 6),
    ])
    thead_html = "".join(
        f"<th data-col='{col}'>{rotulo}</th>" if col is not None else f"<th>{rotulo}</th>"
        for rotulo, col in headers
    )

    linhas_tabela = []
    for i, c in enumerate(casos, start=1):
        cat_raw = str(c.get("cat", ""))
        y_cnt = int(c.get("y_cnt", 0))
        r_cnt = int(c.get("r_cnt", 0))
        prio = float(c.get("prio", 0.0))
        y_fpfn = f"{c['yolo_fp']}/{c['yolo_fn']}" if c.get("yolo_fp") is not None else "-"
        r_fpfn = f"{c['rfdetr_fp']}/{c['rfdetr_fn']}" if c.get("rfdetr_fp") is not None else "-"
        celula_cat = f"<td data-val='{html.escape(cat_raw)}'><code>{html.escape(cat_raw)}</code></td>" if mostrar_cat else ""
        linhas_tabela.append(
            f"<tr data-cat='{html.escape(cat_raw)}' data-search='{html.escape(str(c.get('image_id', '')).lower())}'>"
            f"<td data-val='{i}'>{i}</td>"
            f"<td data-val='{html.escape(str(c.get('image_id', '')))}'><code>{html.escape(str(c.get('image_id', '')))}</code></td>"
            f"{celula_cat}"
            f"<td data-val='{y_cnt}'>{y_cnt}</td>"
            f"<td>{y_fpfn}</td>"
            f"<td data-val='{r_cnt}'>{r_cnt}</td>"
            f"<td>{r_fpfn}</td>"
            f"<td data-val='{prio:.4f}'>{prio:.2f}</td></tr>"
        )

    filtro_cat_html = (
        f"<select id='filtroCat'><option value=''>Todas as categorias</option>{opcoes_cat}</select>"
        if mostrar_cat
        else ""
    )

    y_mod = modelos.get("yolo26", {})
    r_mod = modelos.get("rfdetr", {})
    y_sum = sum(int(c.get("y_cnt", 0)) for c in casos)
    r_sum = sum(int(c.get("r_cnt", 0)) for c in casos)

    tk_graficos = (
        f"RF-DETR ganha em recall ({float(r_mod.get('recall', 0)):.2f} vs {float(y_mod.get('recall', 0)):.2f}) "
        f"e F1 ({float(r_mod.get('f1', 0)):.2f} vs {float(y_mod.get('f1', 0)):.2f}), mas eleva FP "
        f"({r_mod.get('fp', 0)} vs {y_mod.get('fp', 0)}); FN segue como gargalo principal."
        if y_mod and r_mod
        else "Sem métricas 1:1 para síntese automática dos gráficos."
    )
    tk_sintese = (
        "YOLO26 é o baseline conservador (maior precisão); RF-DETR é mais agressivo e exige revisão/pós-filtro de FP."
        if y_mod and r_mod
        else "Tabela síntese indisponível neste split."
    )
    tk_casos = (
        f"Em cenas densas, ambos ficam bem abaixo do GT estimado; nos top casos, RF-DETR soma {r_sum} caixas vs {y_sum} do YOLO26."
        if casos
        else "Sem casos priorizados para leitura de contagem."
    )
    tk_painel = (
        "Multidões em perspectiva explicam o FN alto; oclusão, poses atípicas e ruído explicam o salto de FP no RF-DETR."
    )
    tk_tabela = (
        f"Ranking ordenado por prioridade (erro/divergência); {len(casos)} casos em triagem"
        + (f" (categoria única: <code>{html.escape(categorias[0])}</code>, coluna ocultada)." if len(categorias) == 1 else ".")
    )

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8"/>
<title>Relatório Qualitativo Zero-Shot ({split})</title>
<style>
  :root {{ --bg:#0f1218; --card:#171c25; --line:#283040; --txt:#e8edf5; --muted:#9aa6b8; --gt:#2ecc71; --y:#3498db; --r:#f39c12; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; font-family:Segoe UI,Arial,sans-serif; background:var(--bg); color:var(--txt); }}
  h1,h2 {{ margin:0 0 12px; }} h1 {{ font-size:24px; display:flex; align-items:center; gap:10px; }} h2 {{ font-size:18px; margin-top:24px; color:#d4deee; }}
  .sub {{ color:var(--muted); margin-bottom:20px; font-size:14px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-bottom:18px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }}
  .kpi {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:14px; }}
  .chart {{ width:100%; height:auto; background:#131820; border-radius:8px; }}
  .chart.wide {{ max-width:100%; }}
  .bar {{ cursor:pointer; transition:opacity .15s; }} .bar:hover {{ opacity:.82; }}
  .axis,.label {{ fill:#c4d0e0; font-size:12px; }} .val {{ fill:#f2f6fc; font-size:12px; font-weight:600; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:16px; font-size:13px; color:var(--muted); margin:8px 0 4px; }}
  .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }}
  .toolbar {{ display:flex; flex-wrap:wrap; gap:10px; margin-bottom:10px; }}
  input,select {{ background:#131820; color:var(--txt); border:1px solid var(--line); border-radius:8px; padding:8px 10px; font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border-radius:10px; overflow:hidden; }}
  th,td {{ padding:10px 12px; border-bottom:1px solid var(--line); text-align:left; font-size:13px; }}
  th {{ background:#1f2633; color:#cdd7e6; cursor:pointer; user-select:none; }}
  .panel {{ width:100%; border-radius:10px; border:1px solid var(--line); margin-top:8px; }}
  .note {{ background:#1b2230; border-left:4px solid var(--r); padding:12px 14px; border-radius:6px; color:#d7e0ec; font-size:13px; }}
  .takeaway {{ margin:10px 0 0; padding:9px 12px; background:#131923; border-left:3px solid var(--y); border-radius:5px; color:#dce6f5; font-size:13px; }}
  .muted {{ color:var(--muted); font-size:13px; }}
  code {{ background:#222a38; color:#f2f6fc; padding:2px 6px; border-radius:4px; font-size:13px; }}
  #tip {{ position:fixed; pointer-events:none; display:none; background:#0b0e13; color:#f2f6fc; border:1px solid #41506b; padding:6px 10px; border-radius:6px; font-size:12px; z-index:99; }}
</style>
</head>
<body>
  <div id="tip"></div>
  <h1>Relatório Qualitativo Zero-Shot <code>{split}</code></h1>
  <div class="sub">YOLO26 vs. RF-DETR no WIDER Person (sem fine-tuning) • score_min={score_min} • iou_thresh={iou_th} • Fonte: <code>{html.escape(json_path.name)}</code></div>

  <div class="grid">
    <div class="card"><div class="muted">GT Oficial Elegível</div><div class="kpi">{'Sim' if gt_ok else 'Não'}</div></div>
    <div class="card"><div class="muted">score_min / iou_thresh</div><div class="kpi">{score_min} / {iou_th}</div></div>
    <div class="card"><div class="muted">Imagens no Split</div><div class="kpi">{cob.get('dataset',0)}</div></div>
    <div class="card"><div class="muted">Corrompidas (cache)</div><div class="kpi">{len(inc.get('corrompidas',[]))}</div></div>
  </div>

  <div class="note">
    <strong>Aviso metodológico:</strong> Os gráficos e métricas 1:1 (TP, FP, FN, Precision, Recall, F1) são complementares para auditoria visual no limiar IoU configurado e <strong>não substituem</strong> o AP/mAP oficial da etapa COCO. Consenso visual sem GT não comprova acurácia.
  </div>

  <h2>1. Gráficos Comparativos (1:1 no limiar IoU)</h2>
  <div class="legend">
    <span><i class="dot" style="background:var(--gt)"></i>GT (apenas no gráfico por caso: yolo_tp + yolo_fn)</span>
    <span><i class="dot" style="background:var(--y)"></i>YOLO26</span>
    <span><i class="dot" style="background:var(--r)"></i>RF-DETR</span>
  </div>
  <div class="charts">
    <div class="card"><strong>Precision / Recall / F1</strong>{svg_barras_metricas(modelos)}</div>
    <div class="card"><strong>TP / FP / FN</strong>{svg_barras_tpfpfn(modelos)}</div>
  </div>
  {takeaway_html(tk_graficos)}

  <h2>1b. Síntese Comparativa</h2>
  <div class="card">{tabela_sintese_html(modelos, casos)}</div>
  {takeaway_html(tk_sintese)}

  <h2>2. Contagem por Caso Priorizado (GT vs. Modelos)</h2>
  <div class="card">{svg_contagem_casos(casos)}</div>
  {takeaway_html(tk_casos)}

  <h2>3. Painel Visual de Erros</h2>
  {painel_html}
  {takeaway_html(tk_painel)}

  <h2>4. Tabela de Casos Inspecionados</h2>
  <div class="toolbar">
    <input id="busca" type="search" placeholder="Filtrar por imagem (ex.: 000319)..."/>
    {filtro_cat_html}
  </div>
  <table id="tabelaCasos">
    <thead><tr>{thead_html}</tr></thead>
    <tbody>{''.join(linhas_tabela)}</tbody>
  </table>
  {takeaway_html(tk_tabela)}

  <h2>5. Conclusão</h2>
  <div class="card">
    {conclusao_html(modelos, casos, gt_ok, split_raw)}
    {obs_html(resumo, json_path)}
  </div>

  <script>
    // exibe tooltip nas barras svg
    const tip = document.getElementById("tip");
    document.querySelectorAll(".bar").forEach((el) => {{
      el.addEventListener("mousemove", (e) => {{
        tip.textContent = el.dataset.tip || "";
        tip.style.display = "block";
        tip.style.left = (e.clientX + 12) + "px";
        tip.style.top = (e.clientY + 12) + "px";
      }});
      el.addEventListener("mouseleave", () => {{ tip.style.display = "none"; }});
    }});

    // filtra linhas por busca e categoria quando disponível
    const busca = document.getElementById("busca");
    const filtroCat = document.getElementById("filtroCat");
    const tbody = document.querySelector("#tabelaCasos tbody");
    function aplicarFiltro() {{
      const q = (busca.value || "").trim().toLowerCase();
      const cat = filtroCat ? filtroCat.value : "";
      [...tbody.rows].forEach((tr) => {{
        const okBusca = !q || (tr.dataset.search || "").includes(q);
        const okCat = !cat || tr.dataset.cat === cat;
        tr.style.display = (okBusca && okCat) ? "" : "none";
      }});
    }}
    busca.addEventListener("input", aplicarFiltro);
    if (filtroCat) filtroCat.addEventListener("change", aplicarFiltro);

    // ordena tabela ao clicar no cabeçalho
    let asc = true;
    document.querySelectorAll("#tabelaCasos th[data-col]").forEach((th) => {{
      th.addEventListener("click", () => {{
        const col = Number(th.dataset.col);
        asc = !asc;
        const rows = [...tbody.rows].sort((a, b) => {{
          const av = a.cells[col]?.dataset.val ?? a.cells[col]?.textContent ?? "";
          const bv = b.cells[col]?.dataset.val ?? b.cells[col]?.textContent ?? "";
          const an = Number(av), bn = Number(bv);
          if (!Number.isNaN(an) && !Number.isNaN(bn)) return asc ? an - bn : bn - an;
          return asc ? String(av).localeCompare(String(bv)) : String(bv).localeCompare(String(av));
        }});
        rows.forEach((r) => tbody.appendChild(r));
      }});
    }});
  </script>
</body>
</html>
"""

def main() -> None:
    # resolve caminhos e grava o relatório html
    parser = argparse.ArgumentParser(description="Consolida o JSON qualitativo em relatório HTML com gráficos")
    parser.add_argument("--dir-baseline", type=Path, default=DIR_BASELINE)
    parser.add_argument("--split", choices=("val", "train", "test"), default="val")
    parser.add_argument("--input-json", type=Path, default=None)
    parser.add_argument("--output-html", type=Path, default=None)
    args = parser.parse_args()

    json_path = args.input_json or (args.dir_baseline / "qualitativo" / f"resumo_qualitativo_{args.split}.json")
    if not json_path.is_file():
        # busca o json mais recente do split quando há sufixo de hash
        candidatos = sorted(
            (args.dir_baseline / "qualitativo").glob(f"resumo_qualitativo_{args.split}_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidatos:
            json_path = candidatos[0]
        else:
            raise FileNotFoundError(f"JSON não encontrado: {json_path}")

    resumo = ler_json(json_path)
    out_html = args.output_html or (json_path.parent / f"relatorio_analise_qualitativa_{resumo.get('split', args.split)}.html")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(gerar_html(resumo, json_path), encoding="utf-8")
    print(f"OK | html={out_html.resolve()}")

if __name__ == "__main__":
    main()