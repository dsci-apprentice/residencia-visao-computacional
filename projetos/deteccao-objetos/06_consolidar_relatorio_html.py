from __future__ import annotations
import argparse
import html
import json
from pathlib import Path
from typing import Any

# ancora no diretório do script para evitar dependência do cwd
BASE_DIR = Path(__file__).resolve().parent
DIR_BASELINE = BASE_DIR / "runs/baseline"

def ler_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

def gerar_html_dinamico(resumo: dict[str, Any], json_path: Path) -> str:
    split_raw = str(resumo.get("split") or "val")
    split = html.escape(split_raw)
    json_name = html.escape(json_path.name)
    painel_raw = resumo.get("painel_png")
    painel_src = html.escape(Path(painel_raw).name) if painel_raw else ""
    # escapa </ para não fechar a tag <script> prematuramente
    payload_json = json.dumps(resumo, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8"/>
<title>Relatório Qualitativo Dinâmico ({split})</title>
<style>
  :root {{ --bg:#0f1218; --card:#171c25; --line:#283040; --txt:#e8edf5; --muted:#9aa6b8; --gt:#2ecc71; --y:#3498db; --r:#f39c12; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; font-family:Segoe UI,Arial,sans-serif; background:var(--bg); color:var(--txt); }}
  h1,h2 {{ margin:0 0 12px; }} h1 {{ font-size:24px; }} h2 {{ font-size:18px; margin-top:24px; color:#d4deee; }}
  .sub {{ color:var(--muted); margin-bottom:16px; font-size:14px; }}
  .toolbar {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:14px; }}
  input,select,button {{ background:#131820; color:var(--txt); border:1px solid var(--line); border-radius:8px; padding:8px 10px; font-size:13px; }}
  button {{ cursor:pointer; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:18px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }}
  .kpi {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:14px; }}
  .chart {{ width:100%; height:auto; background:#131820; border-radius:8px; }}
  .axis,.label {{ fill:#c4d0e0; font-size:12px; }} .val {{ fill:#f2f6fc; font-size:12px; font-weight:600; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border-radius:10px; overflow:hidden; }}
  th,td {{ padding:10px 12px; border-bottom:1px solid var(--line); text-align:left; font-size:13px; }}
  th {{ background:#1f2633; color:#cdd7e6; cursor:pointer; user-select:none; }}
  .panel {{ width:100%; border-radius:10px; border:1px solid var(--line); margin-top:8px; }}
  .muted {{ color:var(--muted); font-size:13px; }}
  code {{ background:#222a38; color:#f2f6fc; padding:2px 6px; border-radius:4px; font-size:13px; }}
  #tip {{ position:fixed; pointer-events:none; display:none; background:#0b0e13; color:#f2f6fc; border:1px solid #41506b; padding:6px 10px; border-radius:6px; font-size:12px; z-index:99; }}
</style>
</head>
<body>
  <div id="tip"></div>
  <h1>Relatório Qualitativo Dinâmico <code>{split}</code></h1>
  <div class="sub" id="metaSub">Fonte padrão: <code>{json_name}</code></div>

  <div class="toolbar">
    <label class="muted">Carregar JSON: <input id="jsonFile" type="file" accept=".json,application/json"/></label>
    <button id="btnReload" type="button">Recarregar JSON</button>
    <button id="btnReset" type="button">Restaurar embutido</button>
    <input id="busca" type="search" placeholder="Filtrar imagem..."/>
    <select id="filtroCat"><option value="">Todas as categorias</option></select>
    <label class="muted">FP/FN mín. (YOLO): <input id="minErro" type="number" min="0" step="1" value="0" style="width:84px"/></label>
  </div>

  <div class="grid" id="kpis"></div>

  <div class="charts">
    <div class="card"><strong>Precision / Recall / F1</strong><div id="chartMetrics"></div></div>
    <div class="card"><strong>TP / FP / FN</strong><div id="chartCounts"></div></div>
  </div>

  <h2>Contagem por Caso Priorizado</h2>
  <div class="card"><div id="chartCases"></div></div>

  <h2>Painel Visual de Erros</h2>
  <div id="panelBox"></div>

  <h2>Tabela de Casos</h2>
  <table id="tabelaCasos">
    <thead>
      <tr>
        <th data-col="0">#</th>
        <th data-col="1">Imagem</th>
        <th data-col="2">Categoria</th>
        <th data-col="3">Y (cnt)</th>
        <th>Y FP/FN</th>
        <th data-col="5">R (cnt)</th>
        <th>R FP/FN</th>
        <th data-col="7">Prioridade</th>
      </tr>
    </thead>
    <tbody></tbody>
  </table>

  <script>
    const EMBEDDED = {payload_json};
    const DEFAULT_JSON = {json.dumps(json_path.name)};
    const PANEL_SRC = {json.dumps(painel_src)};
    const STORAGE_KEY = "detecao_objetos_relatorio_" + {json.dumps(split_raw)};
    let currentData = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null") || EMBEDDED;
    let sortCol = 7, sortAsc = false;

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

    function svgGrouped(modelos, keys, isFloat, w=520, h=220) {{
      const nomes = Object.keys(modelos || {{}});
      if (!nomes.length) return "<p class='muted'>Sem métricas oficiais 1:1.</p>";
      const cores = {{ yolo26: "#3498db", rfdetr: "#f39c12" }};
      const padL = 54, padB = 34, padT = 24, pW = w - padL - 18, pH = h - padB - padT;
      const maxV = isFloat ? 1.0 : Math.max(1, ...nomes.flatMap(m => keys.map(k => Number(modelos[m]?.[k] || 0))));
      const gW = pW / keys.length, bW = Math.min(42, (gW * 0.72) / nomes.length);
      let out = `<svg viewBox="0 0 ${{w}} ${{h}}" class="chart"><line x1="${{padL}}" y1="${{padT}}" x2="${{padL}}" y2="${{padT+pH}}" stroke="#556278"/><line x1="${{padL}}" y1="${{padT+pH}}" x2="${{w-14}}" y2="${{padT+pH}}" stroke="#556278"/>`;
      keys.forEach((k, gi) => {{
        const gx = padL + gi * gW + gW * 0.14;
        nomes.forEach((m, mi) => {{
          const val = Number(modelos[m]?.[k] || 0);
          const bh = pH * Math.max(0, Math.min(1, val / maxV));
          const x = gx + mi * (bW + 6), y = padT + pH - bh;
          const labelVal = isFloat ? val.toFixed(2) : String(Math.round(val));
          out += `<rect data-tip="${{m}} | ${{k}}: ${{isFloat ? val.toFixed(4) : val}}" x="${{x.toFixed(1)}}" y="${{y.toFixed(1)}}" width="${{bW.toFixed(1)}}" height="${{bh.toFixed(1)}}" rx="3" fill="${{cores[m] || '#95a5a6'}}"/>`;
          out += `<text x="${{(x+bW/2).toFixed(1)}}" y="${{(y-5).toFixed(1)}}" text-anchor="middle" class="val">${{labelVal}}</text>`;
        }});
        out += `<text x="${{(padL+gi*gW+gW/2).toFixed(1)}}" y="${{h-10}}" text-anchor="middle" class="label">${{k.toUpperCase()}}</text>`;
      }});
      return out + "</svg>";
    }}

    function svgCases(casos) {{
      if (!casos.length) return "<p class='muted'>Nenhum caso corresponde aos filtros.</p>";
      const w = 920, h = 250, padL = 48, padB = 48, padT = 24, pW = w - padL - 18, pH = h - padB - padT;
      const maxV = Math.max(1, ...casos.flatMap(c => [Number(c.y_cnt||0), Number(c.r_cnt||0), Number((c.yolo_tp||0)+(c.yolo_fn||0))]));
      const gW = pW / casos.length, bW = Math.min(22, (gW * 0.72) / 3);
      let out = `<svg viewBox="0 0 ${{w}} ${{h}}" class="chart"><line x1="${{padL}}" y1="${{padT}}" x2="${{padL}}" y2="${{padT+pH}}" stroke="#556278"/><line x1="${{padL}}" y1="${{padT+pH}}" x2="${{w-14}}" y2="${{padT+pH}}" stroke="#556278"/>`;
      casos.forEach((c, i) => {{
        const gt = Number((c.yolo_tp||0)+(c.yolo_fn||0));
        const serie = [["GT", gt, "#2ecc71"], ["YOLO26", Number(c.y_cnt||0), "#3498db"], ["RF-DETR", Number(c.r_cnt||0), "#f39c12"]];
        const gx = padL + i * gW + gW * 0.14;
        serie.forEach(([lbl, val, cor], si) => {{
          const bh = pH * (val / maxV), x = gx + si * (bW + 3), y = padT + pH - bh;
          out += `<rect data-tip="${{c.image_id}} | ${{lbl}}: ${{val}}" x="${{x.toFixed(1)}}" y="${{y.toFixed(1)}}" width="${{bW.toFixed(1)}}" height="${{bh.toFixed(1)}}" rx="2" fill="${{cor}}"/>`;
          out += `<text x="${{(x+bW/2).toFixed(1)}}" y="${{(y-4).toFixed(1)}}" text-anchor="middle" class="val">${{val}}</text>`;
        }});
        out += `<text x="${{(padL+i*gW+gW/2).toFixed(1)}}" y="${{h-24}}" text-anchor="middle" class="label">${{String(c.image_id).split("/").pop()}}</text>`;
      }});
      return out + "</svg>";
    }}

    function render() {{
      const d = currentData || {{}};
      const thr = d.thresholds || {{}};
      const cob = d.cobertura || {{}};
      const modelos = d.resultados_oficiais?.modelos || {{}};
      const allCasos = Array.isArray(d.top_casos) ? d.top_casos : [];

      const selCat = document.getElementById("filtroCat");
      const prevCat = selCat.value;
      const cats = [...new Set(allCasos.map(c => c.cat).filter(Boolean))].sort();
      selCat.innerHTML = '<option value="">Todas as categorias</option>' + cats.map(c => `<option value="${{c}}">${{c}}</option>`).join("");
      selCat.value = cats.includes(prevCat) ? prevCat : "";

      const q = (document.getElementById("busca").value || "").trim().toLowerCase();
      const minErro = Number(document.getElementById("minErro").value || 0);
      const filtrados = allCasos.filter(c => {{
        const errY = Number(c.yolo_fp || 0) + Number(c.yolo_fn || 0);
        return (!q || String(c.image_id || "").toLowerCase().includes(q))
            && (!selCat.value || c.cat === selCat.value)
            && errY >= minErro;
      }});

      const getVal = (c, idx, i) => [i, String(c.image_id||""), String(c.cat||""), Number(c.y_cnt||0), 0, Number(c.r_cnt||0), 0, Number(c.prio||0)][idx];
      const ordenados = filtrados.map((c, i) => ({{ c, i }})).sort((a, b) => {{
        const av = getVal(a.c, sortCol, a.i), bv = getVal(b.c, sortCol, b.i);
        const cmp = (typeof av === "number" && typeof bv === "number") ? av - bv : String(av).localeCompare(String(bv));
        return sortAsc ? cmp : -cmp;
      }});

      document.getElementById("kpis").innerHTML = [
        ["Split", d.split || "val"],
        ["score_min / IoU", `${{thr.score_min ?? "-"}} / ${{thr.iou_thresh ?? "-"}}`],
        ["Casos visíveis", `${{ordenados.length}} / ${{allCasos.length}}`],
        ["Imagens split", cob.dataset ?? 0],
      ].map(([k, v]) => `<div class="card"><div class="muted">${{k}}</div><div class="kpi">${{v}}</div></div>`).join("");

      document.getElementById("chartMetrics").innerHTML = svgGrouped(modelos, ["precision", "recall", "f1"], true);
      document.getElementById("chartCounts").innerHTML = svgGrouped(modelos, ["tp", "fp", "fn"], false);
      document.getElementById("chartCases").innerHTML = svgCases(ordenados.map(x => x.c));
      bindTips(document.body);

      document.getElementById("panelBox").innerHTML = PANEL_SRC
        ? `<img src="${{PANEL_SRC}}" alt="Painel de erros" class="panel"/>`
        : "<p class='muted'>Sem painel PNG associado.</p>";

      document.querySelector("#tabelaCasos tbody").innerHTML = ordenados.map(({{ c }}, pos) => {{
        const yF = c.yolo_fp != null ? `${{c.yolo_fp}}/${{c.yolo_fn}}` : "-";
        const rF = c.rfdetr_fp != null ? `${{c.rfdetr_fp}}/${{c.rfdetr_fn}}` : "-";
        return `<tr><td>${{pos+1}}</td><td><code>${{c.image_id}}</code></td><td><code>${{c.cat||""}}</code></td><td>${{c.y_cnt||0}}</td><td>${{yF}}</td><td>${{c.r_cnt||0}}</td><td>${{rF}}</td><td>${{Number(c.prio||0).toFixed(2)}}</td></tr>`;
      }}).join("");
    }}

    async function carregarJsonExterno() {{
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
    document.getElementById("btnReload").addEventListener("click", carregarJsonExterno);
    document.getElementById("btnReset").addEventListener("click", () => {{
      localStorage.removeItem(STORAGE_KEY);
      currentData = EMBEDDED;
      document.getElementById("metaSub").innerHTML = `Fonte ativa: <code>${{DEFAULT_JSON}}</code> (embutido)`;
      render();
    }});
    ["busca", "filtroCat", "minErro"].forEach(id => document.getElementById(id).addEventListener("input", render));
    document.querySelectorAll("#tabelaCasos th[data-col]").forEach(th => {{
      th.addEventListener("click", () => {{
        const col = Number(th.dataset.col);
        sortAsc = (sortCol === col) ? !sortAsc : false;
        sortCol = col;
        render();
      }});
    }});

    carregarJsonExterno();
  </script>
</body>
</html>
"""

def main() -> None:
    parser = argparse.ArgumentParser(description="Gera relatório HTML dinâmico a partir do JSON qualitativo")
    parser.add_argument("--dir-baseline", type=Path, default=DIR_BASELINE)
    parser.add_argument("--split", choices=("val", "train", "test"), default="val")
    parser.add_argument("--input-json", type=Path, default=None)
    parser.add_argument("--output-html", type=Path, default=None)
    args = parser.parse_args()

    json_path = args.input_json or (args.dir_baseline / "qualitativo" / f"resumo_qualitativo_{args.split}.json")
    if not json_path.is_file():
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
    out_html.write_text(gerar_html_dinamico(resumo, json_path), encoding="utf-8")
    print(f"OK | html={out_html.resolve()}")

if __name__ == "__main__":
    main()