from __future__ import annotations
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent

def ler_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

def ler_json_opcional(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

def _hash_arquivo(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]

def ultima_linha_csv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8", newline="") as f:
        linhas = [row for row in csv.DictReader(f) if any((v or "").strip() for v in row.values())]
    return linhas[-1] if linhas else {}

def _to_float(raw: Any) -> float | None:
    if raw in (None, ""):
        return None
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return None

def extrair_resumo_rfdetr_csv(csv_path: Path) -> dict[str, Any]:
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
            # varre do início ao fim para reter o último valor válido de cada métrica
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

def gerar_html_dinamico(dados: dict[str, Any], json_name: str) -> str:
    # escapa </ para não fechar a tag <script> prematuramente
    payload_json = json.dumps(dados, ensure_ascii=False).replace("</", "<\\/")
    json_esc = html.escape(json_name)

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8"/>
<title>Comparativo Dinâmico — Baseline vs. Piloto 3 Épocas</title>
<style>
  :root {{ --bg:#0f1218; --card:#171c25; --line:#283040; --txt:#e8edf5; --muted:#9aa6b8; --y:#3498db; --r:#f39c12; --warn:#e67e22; --ok:#2ecc71; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; font-family:Segoe UI,Arial,sans-serif; background:var(--bg); color:var(--txt); }}
  h1,h2 {{ margin:0 0 12px; }} h1 {{ font-size:24px; display:flex; flex-wrap:wrap; align-items:center; gap:10px; }}
  h2 {{ font-size:18px; margin-top:24px; color:#d4deee; }}
  .sub {{ color:var(--muted); margin-bottom:14px; font-size:14px; }}
  .toolbar {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:16px; }}
  input,select,button {{ background:#131820; color:var(--txt); border:1px solid var(--line); border-radius:8px; padding:8px 10px; font-size:13px; }}
  button {{ cursor:pointer; }}
  .badge {{ font-size:12px; padding:4px 10px; border-radius:999px; border:1px solid; }}
  .badge.warn {{ color:#ffd199; background:#3b2612; border-color:var(--warn); }}
  .badge.ok {{ color:#b8f5cf; background:#123321; border-color:var(--ok); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:18px; }}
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
  <h1>Comparativo Baseline vs. Piloto 3 Épocas <span id="badgeParity" class="badge warn">Verificando</span></h1>
  <div class="sub" id="metaSub">Fonte padrão: <code>{json_esc}</code></div>

  <div class="toolbar">
    <label class="muted">Carregar JSON: <input id="jsonFile" type="file" accept=".json,application/json"/></label>
    <button id="btnReload" type="button">Recarregar JSON</button>
    <button id="btnReset" type="button">Restaurar embutido</button>
    <select id="metricMode">
      <option value="ema">RF-DETR EMA (padrão)</option>
      <option value="raw">RF-DETR Raw mAP@50</option>
    </select>
  </div>

  <div class="grid" id="kpis"></div>
  <div class="note" id="auditNote"></div>

  <h2>1. Gráficos da Rodada Pareada (3 Épocas)</h2>
  <div class="charts">
    <div class="card"><strong>mAP@50 e mAP@50-95</strong><div id="chartMap"></div></div>
    <div class="card"><strong>Tempo Total de Treino</strong><div id="chartTime"></div></div>
  </div>

  <h2>2. Comparativo Direto (3 Épocas)</h2>
  <table>
    <thead><tr><th>Critério</th><th>YOLO26</th><th>RF-DETR</th><th>Observação</th></tr></thead>
    <tbody id="tbodyPaired"></tbody>
  </table>

  <h2>3. Referência Zero-Shot (Baseline) vs. Piloto</h2>
  <table>
    <thead><tr><th>Modelo</th><th>Precision (ZS)</th><th>Recall (ZS)</th><th>F1 (ZS)</th><th>Δ (3ep mAP@50 − ZS F1)</th></tr></thead>
    <tbody id="tbodyBase"></tbody>
  </table>

  <h2>4. Conclusão e Rastreabilidade</h2>
  <div class="card" id="conclusionBox"></div>

  <script>
    const EMBEDDED = {payload_json};
    const DEFAULT_JSON = {json.dumps(json_name)};
    const STORAGE_KEY = "detecao_objetos_comparativo_3ep";
    let currentData = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null") || EMBEDDED;

    const tip = document.getElementById("tip");
    function bindTips(root) {{
      root.querySelectorAll("[data-tip]").forEach((el) => {{
        el.addEventListener("mousemove", (e) => {{
          tip.textContent = el.dataset.tip;
          tip.style.display = "block";
          tip.style.left = (e.clientX + 12) + "px";
          tip.style.top = (e.clientY + 12) + "px";
        }});
        el.addEventListener("mouseleave", () => {{ tip.style.display = "none"; }});
      }});
    }}

    const num = (v, d=4) => (v == null || Number.isNaN(Number(v))) ? "-" : Number(v).toFixed(d);
    const delta = (a, b, d=4) => (a == null || b == null || Number.isNaN(Number(a)) || Number.isNaN(Number(b))) ? "-" : ((a - b >= 0 ? "+" : "") + (a - b).toFixed(d));

    function svgMap(y50, y95, r50, r95) {{
      const series = [["mAP@50", Number(y50||0), Number(r50||0)], ["mAP@50-95", Number(y95||0), Number(r95||0)]];
      const w=560, h=225, padL=52, padB=34, padT=24, pW=w-padL-18, pH=h-padB-padT, gW=pW/2, bW=54;
      let out = `<svg viewBox="0 0 ${{w}} ${{h}}" class="chart"><line x1="${{padL}}" y1="${{padT}}" x2="${{padL}}" y2="${{padT+pH}}" stroke="#556278"/><line x1="${{padL}}" y1="${{padT+pH}}" x2="${{w-14}}" y2="${{padT+pH}}" stroke="#556278"/>`;
      series.forEach(([lbl, yv, rv], i) => {{
        const gx = padL + i*gW + (gW - (bW*2+12))/2;
        [["YOLO26", yv, "#3498db"], ["RF-DETR", rv, "#f39c12"]].forEach(([m, v, cor], j) => {{
          const bh = pH * Math.max(0, Math.min(1, v)), x = gx + j*(bW+12), y = padT + pH - bh;
          out += `<rect data-tip="${{m}} | ${{lbl}}: ${{v.toFixed(4)}}" x="${{x.toFixed(1)}}" y="${{y.toFixed(1)}}" width="${{bW}}" height="${{bh.toFixed(1)}}" rx="3" fill="${{cor}}"/>`;
          out += `<text x="${{(x+bW/2).toFixed(1)}}" y="${{(y-6).toFixed(1)}}" text-anchor="middle" class="val">${{v.toFixed(3)}}</text>`;
        }});
        out += `<text x="${{(gx+bW+6).toFixed(1)}}" y="${{h-10}}" text-anchor="middle" class="label">${{lbl}}</text>`;
      }});
      return out + "</svg>";
    }}

    function svgTime(yt, rt) {{
      const itens = [["YOLO26", Number(yt||0), "#3498db"], ["RF-DETR", Number(rt||0), "#f39c12"]];
      const maxV = Math.max(1, ...itens.map(x => x[1]));
      const w=560, h=225, padL=58, padB=34, padT=24, pW=w-padL-18, pH=h-padB-padT, sW=pW/2, bW=72;
      let out = `<svg viewBox="0 0 ${{w}} ${{h}}" class="chart"><line x1="${{padL}}" y1="${{padT}}" x2="${{padL}}" y2="${{padT+pH}}" stroke="#556278"/><line x1="${{padL}}" y1="${{padT+pH}}" x2="${{w-14}}" y2="${{padT+pH}}" stroke="#556278"/>`;
      itens.forEach(([m, v, cor], i) => {{
        const bh = pH*(v/maxV), x = padL + i*sW + (sW-bW)/2, y = padT + pH - bh;
        out += `<rect data-tip="${{m}}: ${{v.toFixed(2)}}s" x="${{x.toFixed(1)}}" y="${{y.toFixed(1)}}" width="${{bW}}" height="${{bh.toFixed(1)}}" rx="3" fill="${{cor}}"/>`;
        out += `<text x="${{(x+bW/2).toFixed(1)}}" y="${{(y-6).toFixed(1)}}" text-anchor="middle" class="val">${{v.toFixed(1)}}s</text>`;
        out += `<text x="${{(x+bW/2).toFixed(1)}}" y="${{h-10}}" text-anchor="middle" class="label">${{m}}</text>`;
      }});
      return out + "</svg>";
    }}

    function render() {{
      const d = currentData || {{}};
      const mode = document.getElementById("metricMode").value;
      const parOk = Boolean(d.paridade_amostral_yolo);
      const badge = document.getElementById("badgeParity");
      badge.className = "badge " + (parOk ? "ok" : "warn");
      badge.textContent = parOk ? "Paridade amostral confirmada" : "Paridade amostral não confirmada";

      const bMod = d.baseline_zero_shot?.modelos || {{}};
      const bY = bMod.yolo26 || {{}}, bR = bMod.rfdetr || {{}};
      const y3 = d.yolo26_3ep || {{}}, r3 = d.rfdetr_3ep || {{}};
      const yCsv = y3.ultimo_results_csv || {{}}, yDict = y3.manifesto?.metrics_results_dict || {{}};

      const yMap50 = yCsv["metrics/mAP50(B)"] ?? yDict["metrics/mAP50(B)"] ?? null;
      const yMap95 = yCsv["metrics/mAP50-95(B)"] ?? yDict["metrics/mAP50-95(B)"] ?? null;
      const yPrec = yCsv["metrics/precision(B)"] ?? yDict["metrics/precision(B)"] ?? null;
      const yRec  = yCsv["metrics/recall(B)"] ?? yDict["metrics/recall(B)"] ?? null;
      const yTime = y3.manifesto?.tempo_s ?? null;

      const rMap50 = mode === "raw" ? (r3.raw_mAP_50 ?? r3.ema_mAP_50 ?? null) : (r3.ema_mAP_50 ?? null);
      const rMap95 = r3.ema_mAP_50_95 ?? null;
      const rTime  = r3.manifesto?.tempo_s ?? null;
      const fator  = (yTime && rTime && yTime > 0) ? (rTime / yTime).toFixed(2) + "×" : "-";

      document.getElementById("kpis").innerHTML = [
        ["YOLO26 mAP@50", num(yMap50, 3)],
        ["RF-DETR mAP@50", num(rMap50, 3)],
        ["Tempo YOLO26", num(yTime, 1) + (yTime != null ? "s" : "")],
        ["Tempo RF-DETR", num(rTime, 1) + (rTime != null ? "s" : "")],
      ].map(([k, v]) => `<div class="card"><div class="muted">${{k}}</div><div class="kpi">${{v}}</div></div>`).join("");

      document.getElementById("auditNote").innerHTML = `<strong>Auditoria metodológica:</strong> ${{d.aviso_auditoria || ""}}`;
      document.getElementById("chartMap").innerHTML = svgMap(yMap50, yMap95, rMap50, rMap95);
      document.getElementById("chartTime").innerHTML = svgTime(yTime, rTime);
      bindTips(document.body);

      const paired = [
        ["Tempo total (s)", num(yTime, 2), num(rTime, 2), `RF-DETR ~${{fator}}`],
        ["mAP@50 (3ep)", num(yMap50, 4), num(rMap50, 4), mode === "raw" ? "RF-DETR raw" : "RF-DETR EMA"],
        ["mAP@50-95 (3ep)", num(yMap95, 4), num(rMap95, 4), `Raw mAP@50: ${{num(r3.raw_mAP_50, 4)}}`],
        ["Precision / Recall", `${{num(yPrec, 3)}} / ${{num(yRec, 3)}}`, (r3.precision != null && r3.recall != null) ? `${{num(r3.precision, 3)}} / ${{num(r3.recall, 3)}}` : "N/A no log", r3.loss != null ? `loss=${{num(r3.loss, 3)}}` : "-"],
        ["Pesos principais", y3.best_pt_existe ? "Sim" : "Não", r3.best_ema_pth_existe ? "Sim" : "Não", "best.pt vs. checkpoint_best_ema.pth"],
      ];
      document.getElementById("tbodyPaired").innerHTML = paired.map(r => `<tr><td>${{r[0]}}</td><td>${{r[1]}}</td><td>${{r[2]}}</td><td>${{r[3]}}</td></tr>`).join("");

      const baseRows = [
        ["YOLO26", bY, yMap50],
        ["RF-DETR", bR, rMap50],
      ];
      document.getElementById("tbodyBase").innerHTML = baseRows.map(([m, b, m50]) => `<tr><td>${{m}}</td><td>${{num(b.precision, 4)}}</td><td>${{num(b.recall, 4)}}</td><td>${{num(b.f1, 4)}}</td><td><code>${{delta(m50, b.f1, 4)}}</code></td></tr>`).join("");

      const h = d.auditoria_hashes || {{}};
      const winner = (Number(rMap50||0) >= Number(yMap50||0)) ? "RF-DETR" : "YOLO26";
      document.getElementById("conclusionBox").innerHTML = `
        <p><strong>Leitura dinâmica:</strong> <strong>${{winner}}</strong> lidera em mAP@50 (<code>${{delta(rMap50, yMap50, 4)}}</code>), enquanto o <strong>YOLO26</strong> mantém menor custo de treino (<code>${{fator}}</code>).</p>
        <p class="muted"><strong>Hashes:</strong> YOLO26 <code>${{h.manifesto_yolo26 || "-"}}</code> • RF-DETR <code>${{h.manifesto_rfdetr || "-"}}</code> • Baseline <code>${{h.baseline_zero_shot || "-"}}</code></p>
      `;
    }}

    async function carregarExterno() {{
      try {{
        const resp = await fetch(DEFAULT_JSON, {{ cache: "no-store" }});
        if (!resp.ok) throw new Error(resp.status);
        currentData = await resp.json();
        localStorage.setItem(STORAGE_KEY, JSON.stringify(currentData));
        document.getElementById("metaSub").innerHTML = `Fonte ativa: <code>${{DEFAULT_JSON}}</code> (fetch)`;
        render();
      }} catch (_) {{
        // cai para o payload embutido/localStorage quando bloqueado por file://
        document.getElementById("metaSub").innerHTML = `Modo offline/file:// — usando <code>${{DEFAULT_JSON}}</code> embutido ou selecionado.`;
        render();
      }}
    }}

    document.getElementById("jsonFile").addEventListener("change", async (e) => {{
      const f = e.target.files?.[0];
      if (!f) return;
      currentData = JSON.parse(await f.text());
      localStorage.setItem(STORAGE_KEY, JSON.stringify(currentData));
      document.getElementById("metaSub").innerHTML = `Fonte ativa: <code>${{f.name}}</code> (upload)`;
      render();
    }});
    document.getElementById("btnReload").addEventListener("click", carregarExterno);
    document.getElementById("btnReset").addEventListener("click", () => {{
      localStorage.removeItem(STORAGE_KEY);
      currentData = EMBEDDED;
      document.getElementById("metaSub").innerHTML = `Fonte ativa: <code>${{DEFAULT_JSON}}</code> (embutido)`;
      render();
    }});
    document.getElementById("metricMode").addEventListener("change", render);

    carregarExterno();
  </script>
</body>
</html>
"""

def main() -> None:
    parser = argparse.ArgumentParser(description="Consolida baseline zero-shot e piloto pareado 3ep em JSON e HTML dinâmico")
    parser.add_argument("--dir-runs", type=Path, default=BASE_DIR / "runs")
    parser.add_argument("--dir-piloto", type=Path, default=None, help="Opcional: substitui runs/<dir_piloto> (padrão: ft_pilot_fair_3ep)")
    parser.add_argument("--dir-saida", type=Path, default=BASE_DIR / "runs/comparativo_pilot_3ep")
    args = parser.parse_args()

    baseline_path = args.dir_runs / "baseline/metricas_zero_shot_val.json"
    baseline_metrics = ler_json_opcional(baseline_path) or {}

    piloto_root = args.dir_piloto if args.dir_piloto is not None else (args.dir_runs / "ft_pilot_fair_3ep")
    yolo_dir = piloto_root / "yolo26"
    yolo_man_path = yolo_dir / "manifesto_ft_yolo26.json"
    yolo_man = ler_json(yolo_man_path)
    yolo_last = ultima_linha_csv(yolo_dir / "results.csv")

    rf_dir = piloto_root / "rfdetr"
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
    out_html.write_text(gerar_html_dinamico(dados, out_json.name), encoding="utf-8")
    print(f"OK | json={out_json.resolve()} | html={out_html.resolve()}")

if __name__ == "__main__":
    main()