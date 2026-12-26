from __future__ import annotations
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
from typing import Any

def ler_json(path: Path) -> dict[str, Any]:
    # lê json obrigatório em utf-8
    return json.loads(path.read_text(encoding="utf-8"))

def ler_json_opcional(path: Path) -> dict[str, Any] | None:
    # lê json opcional sem interromper o fluxo se ausente ou inválido
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

def _hash_arquivo(path: Path) -> str | None:
    # gera hash curto para rastrear a versão do artefato consolidado
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]

def ultima_linha_csv(path: Path) -> dict[str, str]:
    # retorna a última linha não vazia de um csv
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8", newline="") as f:
        linhas = [row for row in csv.DictReader(f) if any((v or "").strip() for v in row.values())]
    return linhas[-1] if linhas else {}

def _to_float(raw: Any) -> float | None:
    # converte string ou número para float com segurança
    if raw in (None, ""):
        return None
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return None

def extrair_resumo_rfdetr_csv(csv_path: Path) -> dict[str, Any]:
    # lê metrics.csv uma única vez e extrai os últimos valores úteis
    resumo: dict[str, Any] = {
        "linhas": 0,
        "epoch": None,
        "step": None,
        "ema_mAP_50": None,
        "ema_mAP_50_95": None,
        "raw_mAP_50": None,
        "precision": None,
        "recall": None,
        "loss": None,
    }
    if not csv_path.is_file():
        return resumo

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not any((v or "").strip() for v in row.values()):
                continue
            resumo["linhas"] += 1
            for dst, candidatos in (
                ("epoch", ("epoch",)),
                ("step", ("step", "global_step")),
                ("ema_mAP_50", ("val/ema_mAP_50",)),
                ("ema_mAP_50_95", ("val/ema_mAP_50_95",)),
                ("raw_mAP_50", ("val/mAP_50",)),
                ("precision", ("val/ema_precision", "val/precision")),
                ("recall", ("val/ema_recall", "val/recall")),
                ("loss", ("val/loss", "train/loss", "loss")),
            ):
                for col in candidatos:
                    val = _to_float(row.get(col))
                    if val is not None:
                        resumo[dst] = val
                        break
    return resumo

def extrair_float(d: dict[str, Any], chaves: tuple[str, ...]) -> float | None:
    # extrai o primeiro valor conversível para float entre as chaves informadas
    for k in chaves:
        val = _to_float(d.get(k))
        if val is not None:
            return val
    return None

def fmt_num(val: float | None, dec: int = 4) -> str:
    # formata número decimal ou traço quando ausente
    if val is None:
        return "-"
    return f"{val:.{dec}f}"

def fmt_delta(atual: float | None, base: float | None, dec: int = 4) -> str:
    # formata diferença com sinal explícito
    if atual is None or base is None:
        return "-"
    diff = atual - base
    sinal = "+" if diff >= 0 else ""
    return f"{sinal}{diff:.{dec}f}"

def svg_comparativo_3ep(
    yolo_map50: float | None,
    yolo_map5095: float | None,
    rf_ema50: float | None,
    rf_ema5095: float | None,
) -> str:
    # plota mAP@50 e mAP@50-95 dos dois modelos em svg
    series = [
        ("mAP@50", yolo_map50 or 0.0, rf_ema50 or 0.0),
        ("mAP@50-95", yolo_map5095 or 0.0, rf_ema5095 or 0.0),
    ]
    w, h, pad_l, pad_b, pad_t = 560, 230, 52, 36, 26
    plot_w, plot_h = w - pad_l - 20, h - pad_b - pad_t
    group_w = plot_w / len(series)
    bar_w = 54.0

    partes = [
        f"<svg viewBox='0 0 {w} {h}' class='chart' role='img' aria-label='Comparativo 3 épocas'>",
        f"<line x1='{pad_l}' y1='{pad_t}' x2='{pad_l}' y2='{pad_t + plot_h}' stroke='#556278'/>",
        f"<line x1='{pad_l}' y1='{pad_t + plot_h}' x2='{w - 16}' y2='{pad_t + plot_h}' stroke='#556278'/>",
    ]
    for g in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + plot_h * (1.0 - g)
        partes.append(f"<line x1='{pad_l}' y1='{y:.1f}' x2='{w - 16}' y2='{y:.1f}' stroke='#283040' stroke-dasharray='3,3'/>")
        partes.append(f"<text x='{pad_l - 8}' y='{y + 4:.1f}' text-anchor='end' class='axis'>{g:.2f}</text>")

    for i, (rotulo, y_val, r_val) in enumerate(series):
        gx = pad_l + i * group_w + (group_w - (bar_w * 2 + 12)) / 2
        for j, (nome, val, cor) in enumerate([("YOLO26", y_val, "#3498db"), ("RF-DETR (EMA)", r_val, "#f39c12")]):
            bh = plot_h * max(0.0, min(1.0, val))
            x = gx + j * (bar_w + 12)
            y = pad_t + plot_h - bh
            tip = html.escape(f"{nome} | {rotulo}: {val:.4f}")
            partes.append(
                f"<rect class='bar' data-tip='{tip}' x='{x:.1f}' y='{y:.1f}' "
                f"width='{bar_w:.1f}' height='{bh:.1f}' rx='3' fill='{cor}'/>"
            )
            partes.append(f"<text x='{x + bar_w / 2:.1f}' y='{y - 6:.1f}' text-anchor='middle' class='val'>{val:.3f}</text>")
        partes.append(f"<text x='{gx + bar_w + 6:.1f}' y='{h - 10}' text-anchor='middle' class='label'>{html.escape(rotulo)}</text>")

    partes.append("</svg>")
    return "\n".join(partes)

def svg_tempo_3ep(yolo_t: float | None, rf_t: float | None) -> str:
    # plota tempo total de treino em segundos em svg
    itens = [("YOLO26", yolo_t or 0.0, "#3498db"), ("RF-DETR", rf_t or 0.0, "#f39c12")]
    vmax = max(1.0, max(v for _, v, _ in itens))
    w, h, pad_l, pad_b, pad_t = 560, 230, 58, 36, 26
    plot_w, plot_h = w - pad_l - 20, h - pad_b - pad_t
    slot_w = plot_w / len(itens)
    bar_w = 72.0

    partes = [
        f"<svg viewBox='0 0 {w} {h}' class='chart' role='img' aria-label='Tempo de treino 3 épocas'>",
        f"<line x1='{pad_l}' y1='{pad_t}' x2='{pad_l}' y2='{pad_t + plot_h}' stroke='#556278'/>",
        f"<line x1='{pad_l}' y1='{pad_t + plot_h}' x2='{w - 16}' y2='{pad_t + plot_h}' stroke='#556278'/>",
    ]
    for i, (nome, val, cor) in enumerate(itens):
        bh = plot_h * (val / vmax)
        x = pad_l + i * slot_w + (slot_w - bar_w) / 2
        y = pad_t + plot_h - bh
        tip = html.escape(f"{nome}: {val:.2f}s")
        partes.append(
            f"<rect class='bar' data-tip='{tip}' x='{x:.1f}' y='{y:.1f}' "
            f"width='{bar_w:.1f}' height='{bh:.1f}' rx='3' fill='{cor}'/>"
        )
        partes.append(f"<text x='{x + bar_w / 2:.1f}' y='{y - 6:.1f}' text-anchor='middle' class='val'>{val:.1f}s</text>")
        partes.append(f"<text x='{x + bar_w / 2:.1f}' y='{h - 10}' text-anchor='middle' class='label'>{html.escape(nome)}</text>")
    partes.append("</svg>")
    return "\n".join(partes)

def conclusao_comparativo_html(
    paridade_ok: bool,
    motivo_paridade: str,
    y_map50: float | None,
    y_map5095: float | None,
    r_ema50: float | None,
    r_ema5095: float | None,
    y_tempo: float | None,
    r_tempo: float | None,
    b_y_f1: float | None,
    b_r_f1: float | None,
) -> str:
    # gera leitura executiva de trade-off e limites metodológicos em tom adequado para apresentação
    ganhador_map = "RF-DETR" if (r_ema50 or 0.0) >= (y_map50 or 0.0) else "YOLO26"
    fator_tempo = f"{(r_tempo / y_tempo):.2f}×" if (y_tempo and r_tempo and y_tempo > 0) else "-"
    delta_y = fmt_delta(y_map50, b_y_f1, 4)
    delta_r = fmt_delta(r_ema50, b_r_f1, 4)
    diff_map50 = fmt_delta(r_ema50, y_map50, 4)
    diff_map5095 = fmt_delta(r_ema5095, y_map5095, 4)

    if paridade_ok:
        limitacao_txt = (
            "A auditoria cruzada entre os manifestos confirmou equivalência amostral para esta rodada piloto."
        )
    elif motivo_paridade == "sem_verificacao_stems_na_rodada":
        limitacao_txt = (
            "Embora ambos os modelos tenham operado sob o mesmo orçamento (3 épocas, 500 treino, 150 validação "
            "e semente 42), não há verificação cruzada de identidade de amostras registrada entre os manifestos; "
            "por isso, os resultados expressam tendência experimental, não conclusão definitiva entre arquiteturas."
        )
    else:
        limitacao_txt = (
            "Os registros desta rodada não atestam equivalência integral de amostras entre os modelos, "
            "restringindo a leitura a um comparativo exploratório sob orçamento equivalente."
        )

    return (
        f"<p><strong>Síntese da rodada pareada:</strong> O <strong>{ganhador_map}</strong> registrou maior "
        f"qualidade de detecção em 3 épocas (mAP@50 <strong>{fmt_num(r_ema50, 4)}</strong> vs. "
        f"<strong>{fmt_num(y_map50, 4)}</strong>, diferença <code>{diff_map50}</code>; "
        f"mAP@50-95 <strong>{fmt_num(r_ema5095, 4)}</strong> vs. <strong>{fmt_num(y_map5095, 4)}</strong>, "
        f"diferença <code>{diff_map5095}</code>), ao passo que o <strong>YOLO26</strong> apresentou menor custo "
        f"computacional (<strong>{fmt_num(y_tempo, 2)}s</strong> vs. <strong>{fmt_num(r_tempo, 2)}s</strong> — "
        f"RF-DETR ~<strong>{fator_tempo}</strong> superior).</p>"
        f"<p><strong>Evolução vs. zero-shot (baseline):</strong> Os deltas de referência "
        f"(<code>3ep mAP@50 − ZS F1</code>) ficaram em <code>{delta_y}</code> para o YOLO26 e "
        f"<code>{delta_r}</code> para o RF-DETR. Como mAP@50 e F1 1:1 medem grandezas distintas, "
        "o cruzamento funciona apenas como leitura direcional.</p>"
        f"<p><strong>Leitura de trade-off:</strong> O RF-DETR (EMA) concentra-se em precisão de localização "
        "em cenas mais exigentes; o YOLO26 destaca-se por eficiência de tempo no ciclo de treino.</p>"
        f"<p><strong>Limitação metodológica:</strong> {limitacao_txt}</p>"
    )

def gerar_html(dados: dict[str, Any]) -> str:
    # monta relatório html autossuficiente com gráficos, tabelas e conclusão
    paridade_ok = bool(dados.get("paridade_amostral_yolo", False))
    motivo_paridade = str(dados.get("motivo_paridade") or "não informado")
    aviso_auditoria = html.escape(str(dados.get("aviso_auditoria", "")))

    b = dados.get("baseline_zero_shot", {})
    b_modelos = b.get("modelos", b) if isinstance(b, dict) else {}
    b_y = b_modelos.get("yolo26", {}) if isinstance(b_modelos, dict) else {}
    b_r = b_modelos.get("rfdetr", {}) if isinstance(b_modelos, dict) else {}

    y3 = dados.get("yolo26_3ep", {})
    r3 = dados.get("rfdetr_3ep", {})

    y_tempo = extrair_float(y3.get("manifesto", {}), ("tempo_s",))
    r_tempo = extrair_float(r3.get("manifesto", {}), ("tempo_s",))
    fator_tempo = f"{(r_tempo / y_tempo):.2f}×" if (y_tempo and r_tempo and y_tempo > 0) else "-"

    y_metrics = y3.get("manifesto", {}).get("metrics_results_dict", {})
    y_map50 = extrair_float(y3.get("ultimo_results_csv", {}), ("metrics/mAP50(B)",)) or extrair_float(y_metrics, ("metrics/mAP50(B)",))
    y_map5095 = extrair_float(y3.get("ultimo_results_csv", {}), ("metrics/mAP50-95(B)",)) or extrair_float(y_metrics, ("metrics/mAP50-95(B)",))
    y_prec = extrair_float(y3.get("ultimo_results_csv", {}), ("metrics/precision(B)",)) or extrair_float(y_metrics, ("metrics/precision(B)",))
    y_rec = extrair_float(y3.get("ultimo_results_csv", {}), ("metrics/recall(B)",)) or extrair_float(y_metrics, ("metrics/recall(B)",))

    r_ema50 = extrair_float(r3, ("ema_mAP_50",))
    r_ema5095 = extrair_float(r3, ("ema_mAP_50_95",))
    r_raw50 = extrair_float(r3, ("raw_mAP_50",))
    r_prec = extrair_float(r3, ("precision",))
    r_rec = extrair_float(r3, ("recall",))
    r_loss = extrair_float(r3, ("loss",))
    r_step = extrair_float(r3, ("step",))
    r_epoch = extrair_float(r3, ("epoch",))

    if r_prec is not None and r_rec is not None:
        rf_pr_txt = f"{fmt_num(r_prec, 3)} / {fmt_num(r_rec, 3)}"
        rf_pr_obs = "Extraído do log de validação do RF-DETR"
    else:
        rf_pr_txt = "N/A no log"
        partes_obs = [f"RF-DETR reporta EMA mAP@50={fmt_num(r_ema50, 3)}"]
        if r_loss is not None:
            partes_obs.append(f"loss={fmt_num(r_loss, 3)}")
        if r_step is not None:
            partes_obs.append(f"step={int(r_step)}")
        rf_pr_obs = " • ".join(partes_obs)

    b_y_f1 = extrair_float(b_y, ("f1", "F1"))
    b_r_f1 = extrair_float(b_r, ("f1", "F1"))

    badge_cls = "ok" if paridade_ok else "warn"
    badge_txt = "Paridade amostral confirmada" if paridade_ok else "Paridade amostral não confirmada"

    linhas_pareado = [
        ("Tempo total (s)", fmt_num(y_tempo, 2), fmt_num(r_tempo, 2), f"RF-DETR ~{fator_tempo} mais lento"),
        ("mAP@50 (3ep)", fmt_num(y_map50, 4), fmt_num(r_ema50, 4), "YOLO26 bruto vs. RF-DETR EMA"),
        ("mAP@50-95 (3ep)", fmt_num(y_map5095, 4), fmt_num(r_ema5095, 4), f"RF-DETR raw mAP@50: {fmt_num(r_raw50, 4)}"),
        ("Precision / Recall", f"{fmt_num(y_prec, 3)} / {fmt_num(y_rec, 3)}", rf_pr_txt, rf_pr_obs),
        ("Último registro (RF-DETR)", "3 épocas (results.csv)", f"época {int(r_epoch)}" if r_epoch is not None else "-", f"step {int(r_step)}" if r_step is not None else "-"),
        ("Pesos principais", "Sim" if y3.get("best_pt_existe") else "Não", "Sim" if r3.get("best_ema_pth_existe") else "Não", "best.pt vs. checkpoint_best_ema.pth"),
    ]
    trs_pareado = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{html.escape(yv)}</td><td>{html.escape(rv)}</td><td>{html.escape(obs)}</td></tr>"
        for k, yv, rv, obs in linhas_pareado
    )

    linhas_base = [
        ("YOLO26", fmt_num(extrair_float(b_y, ("precision",)), 4), fmt_num(extrair_float(b_y, ("recall",)), 4), fmt_num(b_y_f1, 4), fmt_delta(y_map50, b_y_f1, 4)),
        ("RF-DETR", fmt_num(extrair_float(b_r, ("precision",)), 4), fmt_num(extrair_float(b_r, ("recall",)), 4), fmt_num(b_r_f1, 4), fmt_delta(r_ema50, b_r_f1, 4)),
    ]
    trs_base = "".join(
        f"<tr><td>{html.escape(m)}</td><td>{p}</td><td>{rc}</td><td>{f1}</td><td><code>{d}</code></td></tr>"
        for m, p, rc, f1, d in linhas_base
    )

    hashes = dados.get("auditoria_hashes", {})

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8"/>
<title>Comparativo Baseline vs. Piloto 3 Épocas</title>
<style>
  :root {{ --bg:#0f1218; --card:#171c25; --line:#283040; --txt:#e8edf5; --muted:#9aa6b8; --y:#3498db; --r:#f39c12; --warn:#e67e22; --ok:#2ecc71; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; font-family:Segoe UI,Arial,sans-serif; background:var(--bg); color:var(--txt); }}
  h1,h2 {{ margin:0 0 12px; }} h1 {{ font-size:24px; display:flex; flex-wrap:wrap; align-items:center; gap:10px; }}
  h2 {{ font-size:18px; margin-top:24px; color:#d4deee; }}
  .sub {{ color:var(--muted); margin-bottom:18px; font-size:14px; }}
  .badge {{ font-size:12px; padding:4px 10px; border-radius:999px; border:1px solid; }}
  .badge.warn {{ color:#ffd199; background:#3b2612; border-color:var(--warn); }}
  .badge.ok {{ color:#b8f5cf; background:#123321; border-color:var(--ok); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-bottom:18px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }}
  .kpi {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:14px; }}
  .chart {{ width:100%; height:auto; background:#131820; border-radius:8px; }}
  .bar {{ cursor:pointer; transition:opacity .15s; }} .bar:hover {{ opacity:.85; }}
  .axis,.label {{ fill:#c4d0e0; font-size:12px; }} .val {{ fill:#f2f6fc; font-size:12px; font-weight:600; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border-radius:10px; overflow:hidden; }}
  th,td {{ padding:10px 12px; border-bottom:1px solid var(--line); text-align:left; font-size:13px; }}
  th {{ background:#1f2633; color:#cdd7e6; }}
  .note {{ background:#1b2230; border-left:4px solid var(--warn); padding:12px 14px; border-radius:6px; color:#d7e0ec; font-size:13px; }}
  .muted {{ color:var(--muted); font-size:13px; }}
  code {{ background:#222a38; color:#f2f6fc; padding:2px 6px; border-radius:4px; font-size:13px; }}
  #tip {{ position:fixed; pointer-events:none; display:none; background:#0b0e13; color:#f2f6fc; border:1px solid #41506b; padding:6px 10px; border-radius:6px; font-size:12px; z-index:99; }}
</style>
</head>
<body>
  <div id="tip"></div>
  <h1>Comparativo Baseline vs. Piloto 3 Épocas <span class="badge {badge_cls}">{html.escape(badge_txt)}</span></h1>
  <div class="sub">Consolidação de <code>runs/baseline</code> e <code>runs/ft_pilot_fair_3ep</code></div>

  <div class="grid">
    <div class="card"><div class="muted">YOLO26 mAP@50 (3ep)</div><div class="kpi">{fmt_num(y_map50, 3)}</div></div>
    <div class="card"><div class="muted">RF-DETR EMA mAP@50 (3ep)</div><div class="kpi">{fmt_num(r_ema50, 3)}</div></div>
    <div class="card"><div class="muted">Tempo YOLO26</div><div class="kpi">{fmt_num(y_tempo, 1)}s</div></div>
    <div class="card"><div class="muted">Tempo RF-DETR</div><div class="kpi">{fmt_num(r_tempo, 1)}s</div></div>
  </div>

  <div class="note"><strong>Auditoria metodológica:</strong> {aviso_auditoria}</div>

  <h2>1. Gráficos da Rodada Pareada (3 Épocas)</h2>
  <div class="charts">
    <div class="card"><strong>mAP@50 e mAP@50-95</strong>{svg_comparativo_3ep(y_map50, y_map5095, r_ema50, r_ema5095)}</div>
    <div class="card"><strong>Tempo Total de Treino</strong>{svg_tempo_3ep(y_tempo, r_tempo)}</div>
  </div>

  <h2>2. Comparativo Direto (3 Épocas)</h2>
  <table>
    <thead><tr><th>Critério</th><th>YOLO26</th><th>RF-DETR</th><th>Observação</th></tr></thead>
    <tbody>{trs_pareado}</tbody>
  </table>

  <h2>3. Referência Zero-Shot (Baseline) vs. Piloto</h2>
  <table>
    <thead><tr><th>Modelo</th><th>Precision (ZS)</th><th>Recall (ZS)</th><th>F1 (ZS)</th><th>Δ (3ep mAP@50 − ZS F1)</th></tr></thead>
    <tbody>{trs_base}</tbody>
  </table>

  <h2>4. Conclusão e Limitações</h2>
  <div class="card">
    {conclusao_comparativo_html(paridade_ok, motivo_paridade, y_map50, y_map5095, r_ema50, r_ema5095, y_tempo, r_tempo, b_y_f1, b_r_f1)}
    <p class="muted" style="margin:10px 0 0;">
      <strong>Rastreabilidade:</strong>
      manifesto YOLO26 <code>{html.escape(str(hashes.get('manifesto_yolo26') or '-'))}</code> •
      manifesto RF-DETR <code>{html.escape(str(hashes.get('manifesto_rfdetr') or '-'))}</code> •
      baseline <code>{html.escape(str(hashes.get('baseline_zero_shot') or '-'))}</code>
    </p>
  </div>

  <script>
    // tooltip simples nas barras svg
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
  </script>
</body>
</html>
"""

def main() -> None:
    # consolida métricas, manifestos e gera json + html comparativos
    parser = argparse.ArgumentParser(description="Consolida baseline zero-shot e piloto pareado 3ep em JSON e HTML")
    parser.add_argument("--dir-runs", type=Path, default=Path("runs"))
    parser.add_argument("--dir-saida", type=Path, default=Path("runs/comparativo_pilot_3ep"))
    args = parser.parse_args()

    baseline_path = args.dir_runs / "baseline/metricas_zero_shot_val.json"
    baseline_metrics = ler_json_opcional(baseline_path) or {}

    yolo_dir = args.dir_runs / "ft_pilot_fair_3ep/yolo26"
    yolo_man_path = yolo_dir / "manifesto_ft_yolo26.json"
    yolo_man = ler_json(yolo_man_path)
    yolo_last = ultima_linha_csv(yolo_dir / "results.csv")

    rf_dir = args.dir_runs / "ft_pilot_fair_3ep/rfdetr"
    rf_man_path = rf_dir / "manifesto_ft_rfdetr.json"
    rf_man = ler_json(rf_man_path)
    rf_csv = rf_dir / "train/metrics.csv"
    rf_resumo = extrair_resumo_rfdetr_csv(rf_csv)

    alinhamento_rf = rf_man.get("alinhamento", {}) if isinstance(rf_man.get("alinhamento"), dict) else {}
    paridade_ok = bool(alinhamento_rf.get("paridade_amostral_yolo", False))
    motivo_paridade = str(alinhamento_rf.get("motivo_paridade") or "sem_verificacao_stems_na_rodada")

    dados: dict[str, Any] = {
        "paridade_amostral_yolo": paridade_ok,
        "motivo_paridade": motivo_paridade,
        "aviso_auditoria": (
            "Orçamento pareado (3 ep / 500 train / 150 val / seed 42), "
            "mas paridade amostral do YOLO26 não confirmada no manifesto. "
            "Delta vs. baseline compara mAP@50 do piloto ao F1 zero-shot apenas como referência."
            if not paridade_ok
            else "Paridade amostral confirmada."
        ),
        "auditoria_hashes": {
            "baseline_zero_shot": _hash_arquivo(baseline_path),
            "manifesto_yolo26": _hash_arquivo(yolo_man_path),
            "manifesto_rfdetr": _hash_arquivo(rf_man_path),
        },
        "baseline_zero_shot": baseline_metrics,
        "yolo26_3ep": {
            "manifesto": yolo_man,
            "ultimo_results_csv": yolo_last,
            "best_pt_existe": (yolo_dir / "weights/best.pt").is_file(),
            "last_pt_existe": (yolo_dir / "weights/last.pt").is_file(),
        },
        "rfdetr_3ep": {
            "manifesto": rf_man,
            **rf_resumo,
            "best_ema_pth_existe": (rf_dir / "train/checkpoint_best_ema.pth").is_file(),
            "last_ckpt_existe": (rf_dir / "train/last.ckpt").is_file(),
        },
    }

    args.dir_saida.mkdir(parents=True, exist_ok=True)
    out_json = args.dir_saida / "comparativo_pilot_3ep.json"
    out_html = args.dir_saida / "relatorio_comparativo_pilot_3ep.html"

    out_json.write_text(json.dumps(dados, indent=2, ensure_ascii=False), encoding="utf-8")
    out_html.write_text(gerar_html(dados), encoding="utf-8")
    print(f"OK | json={out_json.resolve()} | html={out_html.resolve()}")

if __name__ == "__main__":
    main()