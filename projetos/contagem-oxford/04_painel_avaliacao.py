from __future__ import annotations
import html
import json
from pathlib import Path

PASTA_SAIDA = Path(__file__).resolve().parent / "saidas"

def svg_metricas(prec: float, rec: float, f1: float) -> str:
    # barras verticais para precision, recall e f1 em percentual
    itens = [("Precision", prec, "#2563eb"), ("Recall", rec, "#10b981"), ("F1", f1, "#6366f1")]
    w, h, base_y = 420, 200, 158
    partes = [f'<svg viewBox="0 0 {w} {h}" width="100%">']
    partes.append(f'<line x1="40" y1="{base_y}" x2="390" y2="{base_y}" stroke="#cbd5e1" stroke-width="2"/>')
    for i, (rotulo, val, cor) in enumerate(itens):
        x = 78 + i * 112
        bh = int(val * 120)
        partes.append(f'<rect x="{x}" y="{base_y - bh}" width="54" height="{bh}" rx="6" fill="{cor}"/>')
        partes.append(f'<text x="{x + 27}" y="{base_y - bh - 7}" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">{val * 100:.1f}%</text>')
        partes.append(f'<text x="{x + 27}" y="{base_y + 22}" text-anchor="middle" font-size="13" fill="#334155">{rotulo}</text>')
    partes.append("</svg>")
    return "".join(partes)

def svg_composicao(tp: int, fp: int, fn: int) -> str:
    # barra horizontal empilhada com proporção de tp, fp e fn
    total = max(1, tp + fp + fn)
    largura_util = 420
    w_tp = (tp / total) * largura_util
    w_fp = (fp / total) * largura_util
    w_fn = (fn / total) * largura_util
    partes = ['<svg viewBox="0 0 460 110" width="100%">']
    x = 20
    for val, ww, cor, rot in [(tp, w_tp, "#10b981", "TP"), (fp, w_fp, "#f59e0b", "FP"), (fn, w_fn, "#ef4444", "FN")]:
        if ww <= 0:
            continue
        partes.append(f'<rect x="{x:.1f}" y="22" width="{ww:.1f}" height="38" fill="{cor}"/>')
        if ww > 34:
            partes.append(f'<text x="{x + ww / 2:.1f}" y="46" text-anchor="middle" font-size="13" font-weight="700" fill="#fff">{rot} {val}</text>')
        x += ww
    partes.append(f'<text x="20" y="88" font-size="12" fill="#475569">TP: {tp} acertos | FP: {fp} extras | FN: {fn} perdidos (soma = {tp + fp + fn})</text>')
    partes.append("</svg>")
    return "".join(partes)

def svg_hist_diff_frames(diffs: list[int], janela: int) -> str:
    # histograma de diff_frames (pred - gt) dentro da janela de pareamento
    if not diffs:
        return "<p>sem pares para exibir</p>"
    bins = list(range(-janela, janela + 1, 5))
    if bins[-1] < janela:
        bins.append(janela)
    contagens = [0] * (len(bins) - 1)
    for d in diffs:
        for i in range(len(bins) - 1):
            if bins[i] <= d <= bins[i + 1]:
                contagens[i] += 1
                break
    max_c = max(1, max(contagens))
    w, h, base_y = 680, 190, 148
    slot = (w - 80) / max(1, len(contagens))
    partes = [f'<svg viewBox="0 0 {w} {h}" width="100%">']
    partes.append(f'<line x1="40" y1="{base_y}" x2="{w - 40}" y2="{base_y}" stroke="#cbd5e1" stroke-width="2"/>')
    for i, c in enumerate(contagens):
        x = 42 + i * slot
        bw = max(8, slot - 8)
        bh = int((c / max_c) * 110)
        partes.append(f'<rect x="{x:.1f}" y="{base_y - bh}" width="{bw:.1f}" height="{bh}" rx="3" fill="#0ea5e9"/>')
        if c > 0:
            partes.append(f'<text x="{x + bw / 2:.1f}" y="{base_y - bh - 5}" text-anchor="middle" font-size="11" fill="#0f172a">{c}</text>')
        partes.append(f'<text x="{x + bw / 2:.1f}" y="{base_y + 18}" text-anchor="middle" font-size="10" fill="#64748b">{bins[i]}..{bins[i + 1]}</text>')
    partes.append(f'<text x="{w / 2:.0f}" y="{h - 6}" text-anchor="middle" font-size="11" fill="#475569">diff_frames (negativo = predição adiantada | positivo = predição atrasada)</text>')
    partes.append("</svg>")
    return "".join(partes)

def linhas_tabela_erros(fps: list[dict], fns: list[dict]) -> str:
    # junta fp e fn em ordem de frame para facilitar a inspeção no vídeo
    linhas = []
    for e in fps:
        linhas.append(("FP", f"track_id {e['id']}", int(e["frame"]), e["direcao"], "#fef3c7", "#92400e"))
    for e in fns:
        linhas.append(("FN", f"gt_id {e['id']}", int(e["frame"]), e["direcao"], "#fee2e2", "#991b1b"))
    linhas.sort(key=lambda item: item[2])
    out = []
    for tipo, ident, frame, direcao, bg, fg in linhas:
        out.append(
            f'<tr><td><span style="background:{bg};color:{fg};padding:2px 8px;border-radius:6px;font-weight:600;font-size:12px">{tipo}</span></td>'
            f'<td>{html.escape(ident)}</td><td><b>{frame}</b></td><td>{html.escape(direcao)}</td></tr>'
        )
    return "".join(out)

def main() -> None:
    aval = json.loads((PASTA_SAIDA / "avaliacao_detalhada.json").read_text(encoding="utf-8"))
    resumo = json.loads((PASTA_SAIDA / "resumo_execucao.json").read_text(encoding="utf-8"))
    par = aval["pareamento"]
    diffs = [int(p["diff_frames"]) for p in aval["pares"]]

    html_doc = f"""<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <title>Painel de Avaliação — {html.escape(str(aval["modelo"]))}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; }}
    .wrap {{ max-width: 980px; margin: 0 auto; display: grid; gap: 16px; }}
    .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px; }}
    .card, .panel {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px; }}
    .lbl {{ font-size: 11px; text-transform: uppercase; color: #64748b; }}
    .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }}
    th {{ color: #475569; font-weight: 600; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div>
      <h1 style="margin:0 0 4px 0;">Avaliação de Contagem — {html.escape(str(aval["modelo"]))}</h1>
      <div style="font-size:13px;color:#475569">janela ±{aval["janela_frames"]} frames | {resumo["frames_inferidos"]}/{resumo["frames_lidos"]} frames (step {resumo["frame_step"]}, escala {resumo["infer_scale"]})</div>
    </div>
    <div class="cards">
      <div class="card"><div class="lbl">TP</div><div class="val" style="color:#10b981">{par["tp"]}</div></div>
      <div class="card"><div class="lbl">FP</div><div class="val" style="color:#f59e0b">{par["fp"]}</div></div>
      <div class="card"><div class="lbl">FN</div><div class="val" style="color:#ef4444">{par["fn"]}</div></div>
      <div class="card"><div class="lbl">Precision</div><div class="val">{par["precision"] * 100:.1f}%</div></div>
      <div class="card"><div class="lbl">Recall</div><div class="val">{par["recall"] * 100:.1f}%</div></div>
      <div class="card"><div class="lbl">F1</div><div class="val" style="color:#6366f1">{par["f1"] * 100:.1f}%</div></div>
      <div class="card"><div class="lbl">MAE Frame</div><div class="val">{par["mae_frames"]:.2f}</div></div>
    </div>
    <div class="grid2">
      <div class="panel"><h3 style="margin:0 0 8px 0;">Métricas</h3>{svg_metricas(par["precision"], par["recall"], par["f1"])}</div>
      <div class="panel"><h3 style="margin:0 0 8px 0;">Composição TP / FP / FN</h3>{svg_composicao(par["tp"], par["fp"], par["fn"])}</div>
    </div>
    <div class="panel"><h3 style="margin:0 0 8px 0;">Distribuição de Erro Temporal (diff_frames)</h3>{svg_hist_diff_frames(diffs, int(aval["janela_frames"]))}</div>
    <div class="panel">
      <h3 style="margin:0 0 8px 0;">Divergências para Inspecionar no Vídeo</h3>
      <table>
        <thead><tr><th>Tipo</th><th>ID</th><th>Frame</th><th>Direção</th></tr></thead>
        <tbody>{linhas_tabela_erros(aval["falsos_positivos"], aval["falsos_negativos"])}</tbody>
      </table>
    </div>
  </div>
</body>
</html>"""

    saida = PASTA_SAIDA / "painel_avaliacao.html"
    saida.write_text(html_doc, encoding="utf-8")
    print(f"painel salvo em {saida}")

if __name__ == "__main__":
    main()