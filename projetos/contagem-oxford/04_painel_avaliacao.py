from __future__ import annotations
import html
import json
from pathlib import Path
from typing import Any

PASTA_SAIDA = Path(__file__).resolve().parent / "saidas"

def _ler_json(caminho: Path) -> dict[str, Any]:
    return json.loads(caminho.read_text(encoding="utf-8"))

def main() -> None:
    aval = _ler_json(PASTA_SAIDA / "avaliacao_detalhada.json")
    resumo = _ler_json(PASTA_SAIDA / "resumo_execucao.json")
    modelo = html.escape(str(aval.get("modelo", "RFDETR")))

    # escapa </ para não fechar a tag <script> prematuramente
    aval_json = json.dumps(aval, ensure_ascii=False).replace("</", "<\\/")
    resumo_json = json.dumps(resumo, ensure_ascii=False).replace("</", "<\\/")

    html_doc = f"""<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <title>Painel de Avaliação Dinâmico — {modelo}</title>
  <style>
    :root {{ --bg:#f8fafc; --card:#fff; --line:#e2e8f0; --txt:#0f172a; --muted:#475569; }}
    * {{ box-sizing:border-box; }}
    body {{ font-family:system-ui,sans-serif; background:var(--bg); color:var(--txt); margin:0; padding:24px; }}
    .wrap {{ max-width:980px; margin:0 auto; display:grid; gap:16px; }}
    .toolbar {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; }}
    input,select,button {{ background:#fff; color:var(--txt); border:1px solid var(--line); border-radius:8px; padding:7px 10px; font-size:13px; }}
    button {{ cursor:pointer; }}
    .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:16px; }}
    .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:10px; }}
    .card,.panel {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; }}
    .lbl {{ font-size:11px; text-transform:uppercase; color:#64748b; }}
    .val {{ font-size:24px; font-weight:700; margin-top:4px; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th,td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); }}
    th {{ color:var(--muted); font-weight:600; cursor:pointer; }}
    .badge {{ padding:2px 8px; border-radius:6px; font-weight:600; font-size:12px; }}
    .fp {{ background:#fef3c7; color:#92400e; }}
    .fn {{ background:#fee2e2; color:#991b1b; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div>
      <h1 style="margin:0 0 4px 0;">Avaliação de Contagem — <span id="modeloTitulo">{modelo}</span></h1>
      <div id="subInfo" style="font-size:13px;color:var(--muted)">Carregando...</div>
    </div>

    <div class="toolbar">
      <label style="font-size:13px;color:var(--muted)">JSON avaliação: <input id="arqAval" type="file" accept=".json,application/json"/></label>
      <button id="btnReload" type="button">Recarregar JSON</button>
      <button id="btnReset" type="button">Restaurar embutido</button>
      <select id="filtroTipo"><option value="">Todos (FP/FN)</option><option value="FP">FP</option><option value="FN">FN</option></select>
      <select id="filtroDir"><option value="">Todas direções</option><option value="descendo">descendo</option><option value="subindo">subindo</option></select>
    </div>

    <div class="cards" id="cards"></div>
    <div class="grid2">
      <div class="panel"><h3 style="margin:0 0 8px 0;">Métricas</h3><div id="svgMetricas"></div></div>
      <div class="panel"><h3 style="margin:0 0 8px 0;">Composição TP / FP / FN</h3><div id="svgComposicao"></div></div>
    </div>
    <div class="panel"><h3 style="margin:0 0 8px 0;">Distribuição de Erro Temporal (diff_frames)</h3><div id="svgHist"></div></div>
    <div class="panel">
      <h3 style="margin:0 0 8px 0;">Divergências para Inspecionar no Vídeo</h3>
      <table id="tabelaErros">
        <thead><tr><th data-k="tipo">Tipo</th><th data-k="ident">ID</th><th data-k="frame">Frame</th><th data-k="direcao">Direção</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <script>
    const EMBED_AVAL = {aval_json};
    const EMBED_RESUMO = {resumo_json};
    const KEY = "contagem_oxford_painel_v1";
    let state = JSON.parse(localStorage.getItem(KEY) || "null") || {{ aval: EMBED_AVAL, resumo: EMBED_RESUMO, fonte: "embutido" }};
    let sortKey = "frame", sortAsc = true;

    function svgMetricas(p, r, f1) {{
      const itens = [["Precision", p, "#2563eb"], ["Recall", r, "#10b981"], ["F1", f1, "#6366f1"]];
      let s = `<svg viewBox="0 0 420 200" width="100%"><line x1="40" y1="158" x2="390" y2="158" stroke="#cbd5e1" stroke-width="2"/>`;
      itens.forEach(([rot, v, cor], i) => {{
        const x = 78 + i * 112, bh = Math.round(Number(v || 0) * 120);
        s += `<rect x="${{x}}" y="${{158 - bh}}" width="54" height="${{bh}}" rx="6" fill="${{cor}}"/>`;
        s += `<text x="${{x + 27}}" y="${{151 - bh}}" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">${{(Number(v || 0) * 100).toFixed(1)}}%</text>`;
        s += `<text x="${{x + 27}}" y="180" text-anchor="middle" font-size="13" fill="#334155">${{rot}}</text>`;
      }});
      return s + "</svg>";
    }}

    function svgComposicao(tp, fp, fn) {{
      const tot = Math.max(1, tp + fp + fn);
      let x = 20, s = `<svg viewBox="0 0 460 110" width="100%">`;
      [[tp, "#10b981", "TP"], [fp, "#f59e0b", "FP"], [fn, "#ef4444", "FN"]].forEach(([v, cor, rot]) => {{
        const w = (v / tot) * 420;
        if (w <= 0) return;
        s += `<rect x="${{x.toFixed(1)}}" y="22" width="${{w.toFixed(1)}}" height="38" fill="${{cor}}"/>`;
        if (w > 34) s += `<text x="${{(x + w / 2).toFixed(1)}}" y="46" text-anchor="middle" font-size="13" font-weight="700" fill="#fff">${{rot}} ${{v}}</text>`;
        x += w;
      }});
      return s + `<text x="20" y="88" font-size="12" fill="#475569">TP: ${{tp}} acertos | FP: ${{fp}} extras | FN: ${{fn}} perdidos (soma = ${{tp + fp + fn}})</text></svg>`;
    }}

    function svgHist(diffs, janela) {{
      if (!diffs.length) return "<p>sem pares para exibir</p>";
      const bins = [];
      for (let b = -janela; b < janela; b += 5) bins.push([b, Math.min(janela, b + 5)]);
      const counts = bins.map(([a, b]) => diffs.filter(d => d >= a && d <= b).length);
      const maxC = Math.max(1, ...counts), slot = 600 / Math.max(1, bins.length);
      let s = `<svg viewBox="0 0 680 190" width="100%"><line x1="40" y1="148" x2="640" y2="148" stroke="#cbd5e1" stroke-width="2"/>`;
      counts.forEach((c, i) => {{
        const [a, b] = bins[i], x = 42 + i * slot, bw = Math.max(8, slot - 8), bh = Math.round((c / maxC) * 110);
        s += `<rect x="${{x.toFixed(1)}}" y="${{148 - bh}}" width="${{bw.toFixed(1)}}" height="${{bh}}" rx="3" fill="#0ea5e9"/>`;
        if (c > 0) s += `<text x="${{(x + bw / 2).toFixed(1)}}" y="${{143 - bh}}" text-anchor="middle" font-size="11" fill="#0f172a">${{c}}</text>`;
        s += `<text x="${{(x + bw / 2).toFixed(1)}}" y="166" text-anchor="middle" font-size="10" fill="#64748b">${{a}}..${{b}}</text>`;
      }});
      return s + `<text x="340" y="184" text-anchor="middle" font-size="11" fill="#475569">diff_frames (negativo = predição adiantada | positivo = predição atrasada)</text></svg>`;
    }}

    function render() {{
      const aval = state.aval || {{}}, resumo = state.resumo || {{}}, par = aval.pareamento || {{}};
      const janela = Number(aval.janela_frames || 20);
      document.getElementById("modeloTitulo").textContent = aval.modelo || "RFDETR";
      document.getElementById("subInfo").textContent = `janela ±${{janela}} frames | ${{resumo.frames_inferidos ?? "-"}}/${{resumo.frames_lidos ?? "-"}} frames (step ${{resumo.frame_step ?? "-"}}, escala ${{resumo.infer_scale ?? "-"}}) | fonte: ${{state.fonte}}`;

      const tp = Number(par.tp || 0), fp = Number(par.fp || 0), fn = Number(par.fn || 0);
      document.getElementById("cards").innerHTML = [
        ["TP", tp, "#10b981"], ["FP", fp, "#f59e0b"], ["FN", fn, "#ef4444"],
        ["Precision", `${{(Number(par.precision || 0) * 100).toFixed(1)}}%`, "#0f172a"],
        ["Recall", `${{(Number(par.recall || 0) * 100).toFixed(1)}}%`, "#0f172a"],
        ["F1", `${{(Number(par.f1 || 0) * 100).toFixed(1)}}%`, "#6366f1"],
        ["MAE Frame", Number(par.mae_frames || 0).toFixed(2), "#0f172a"],
      ].map(([l, v, c]) => `<div class="card"><div class="lbl">${{l}}</div><div class="val" style="color:${{c}}">${{v}}</div></div>`).join("");

      document.getElementById("svgMetricas").innerHTML = svgMetricas(par.precision, par.recall, par.f1);
      document.getElementById("svgComposicao").innerHTML = svgComposicao(tp, fp, fn);
      document.getElementById("svgHist").innerHTML = svgHist((aval.pares || []).map(p => Number(p.diff_frames)), janela);

      const tipoF = document.getElementById("filtroTipo").value;
      const dirF = document.getElementById("filtroDir").value;
      const linhas = [
        ...(aval.falsos_positivos || []).map(e => ({{ tipo: "FP", ident: `track_id ${{e.id}}`, frame: Number(e.frame), direcao: e.direcao }})),
        ...(aval.falsos_negativos || []).map(e => ({{ tipo: "FN", ident: `gt_id ${{e.id}}`, frame: Number(e.frame), direcao: e.direcao }})),
      ].filter(r => (!tipoF || r.tipo === tipoF) && (!dirF || r.direcao === dirF))
       .sort((a, b) => {{
         const cmp = sortKey === "frame" ? (a.frame - b.frame) : String(a[sortKey]).localeCompare(String(b[sortKey]));
         return sortAsc ? cmp : -cmp;
       }});

      document.querySelector("#tabelaErros tbody").innerHTML = linhas.map(r =>
        `<tr><td><span class="badge ${{r.tipo.toLowerCase()}}">${{r.tipo}}</span></td><td>${{r.ident}}</td><td><b>${{r.frame}}</b></td><td>${{r.direcao}}</td></tr>`
      ).join("");
    }}

    async function carregarExterno() {{
      try {{
        const [ra, rr] = await Promise.all([
          fetch("avaliacao_detalhada.json", {{ cache: "no-store" }}),
          fetch("resumo_execucao.json", {{ cache: "no-store" }}),
        ]);
        if (!ra.ok || !rr.ok) throw new Error("fetch");
        state = {{ aval: await ra.json(), resumo: await rr.json(), fonte: "fetch" }};
        localStorage.setItem(KEY, JSON.stringify(state));
      }} catch (_) {{
        // cai para o payload embutido/localStorage quando bloqueado por file://
      }}
      render();
    }}

    document.getElementById("arqAval").addEventListener("change", async (e) => {{
      const f = e.target.files?.[0];
      if (!f) return;
      state = {{ ...state, aval: JSON.parse(await f.text()), fonte: f.name }};
      localStorage.setItem(KEY, JSON.stringify(state));
      render();
    }});
    document.getElementById("btnReload").addEventListener("click", carregarExterno);
    document.getElementById("btnReset").addEventListener("click", () => {{
      localStorage.removeItem(KEY);
      state = {{ aval: EMBED_AVAL, resumo: EMBED_RESUMO, fonte: "embutido" }};
      render();
    }});
    ["filtroTipo", "filtroDir"].forEach(id => document.getElementById(id).addEventListener("change", render));
    document.querySelectorAll("#tabelaErros th[data-k]").forEach(th => {{
      th.addEventListener("click", () => {{
        const k = th.dataset.k;
        sortAsc = (sortKey === k) ? !sortAsc : true;
        sortKey = k;
        render();
      }});
    }});
    carregarExterno();
  </script>
</body>
</html>"""

    saida = PASTA_SAIDA / "painel_avaliacao.html"
    saida.write_text(html_doc, encoding="utf-8")
    print(f"painel salvo em {saida}")

if __name__ == "__main__":
    main()