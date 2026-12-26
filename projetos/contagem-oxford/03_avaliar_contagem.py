from __future__ import annotations
import csv
import json
from pathlib import Path
from typing import Any

PASTA_SAIDA = Path(__file__).resolve().parent / "saidas"
JANELA_FRAMES = 20  # tolerância de ~0.8s a 25 fps para casar predição e gabarito

def ler_eventos(caminho: Path, campo_id: str) -> list[dict[str, Any]]:
    # carrega eventos ordenados por frame para facilitar o pareamento
    eventos: list[dict[str, Any]] = []
    with caminho.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            eventos.append(
                {
                    "id": int(float(row[campo_id])),
                    "frame": int(float(row["frame"])),
                    "direcao": row["direcao"].strip(),
                    "y_base": float(row.get("y_base", 0.0)),
                }
            )
    eventos.sort(key=lambda e: e["frame"])
    return eventos

def parear_eventos(
    pred: list[dict[str, Any]],
    gt: list[dict[str, Any]],
    janela: int = JANELA_FRAMES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    # casa cada evento da predição com o gt mais próximo de mesma direção dentro da janela
    candidatos: list[tuple[int, int, int]] = []
    for p_idx, ep in enumerate(pred):
        for g_idx, eg in enumerate(gt):
            if ep["direcao"] != eg["direcao"]:
                continue
            dist = abs(ep["frame"] - eg["frame"])
            if dist <= janela:
                candidatos.append((dist, p_idx, g_idx))

    candidatos.sort(key=lambda item: item[0])
    pred_usados: set[int] = set()
    gt_usados: set[int] = set()
    pares: list[dict[str, Any]] = []

    for dist, p_idx, g_idx in candidatos:
        if p_idx in pred_usados or g_idx in gt_usados:
            continue
        pred_usados.add(p_idx)
        gt_usados.add(g_idx)
        pares.append(
            {
                "direcao": pred[p_idx]["direcao"],
                "pred_id": pred[p_idx]["id"],
                "gt_id": gt[g_idx]["id"],
                "frame_pred": pred[p_idx]["frame"],
                "frame_gt": gt[g_idx]["frame"],
                "diff_frames": pred[p_idx]["frame"] - gt[g_idx]["frame"],
                "dist_abs": dist,
            }
        )

    falsos_positivos = [ep for i, ep in enumerate(pred) if i not in pred_usados]
    falsos_negativos = [eg for i, eg in enumerate(gt) if i not in gt_usados]
    return pares, falsos_positivos, falsos_negativos

def calcular_metricas(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }

def main() -> None:
    resumo = json.loads((PASTA_SAIDA / "resumo_execucao.json").read_text(encoding="utf-8"))
    pred_ev = ler_eventos(PASTA_SAIDA / "contagem_pred.csv", "track_id")
    gt_ev = ler_eventos(PASTA_SAIDA / "contagem_gt.csv", "id")

    pares, fps, fns = parear_eventos(pred_ev, gt_ev, JANELA_FRAMES)
    metricas = calcular_metricas(len(pares), len(fps), len(fns))
    erro_abs_medio_frame = (
        sum(p["dist_abs"] for p in pares) / len(pares) if pares else 0.0
    )

    print(f"AVALIAÇÃO ({resumo['modelo']}) | janela ±{JANELA_FRAMES} frames")
    print(f"TP={len(pares)} | FP={len(fps)} | FN={len(fns)}")
    print(
        f"Precision={metricas['precision']:.3f} | "
        f"Recall={metricas['recall']:.3f} | "
        f"F1={metricas['f1']:.3f} | "
        f"MAE frame={erro_abs_medio_frame:.2f}"
    )

    print("\nFP (predição sem par no gt):")
    for ep in fps:
        print(f"  track_id={ep['id']:>3} | frame={ep['frame']:>4} | {ep['direcao']}")

    print("\nFN (gt sem par na predição):")
    for eg in fns:
        print(f"  gt_id={eg['id']:>3}    | frame={eg['frame']:>4} | {eg['direcao']}")

    saida = {
        "modelo": resumo["modelo"],
        "janela_frames": JANELA_FRAMES,
        "contagem": {
            "pred": len(pred_ev),
            "gt": len(gt_ev),
            "diff": len(pred_ev) - len(gt_ev),
        },
        "pareamento": {
            "tp": len(pares),
            "fp": len(fps),
            "fn": len(fns),
            "mae_frames": round(erro_abs_medio_frame, 2),
            **metricas,
        },
        "falsos_positivos": fps,
        "falsos_negativos": fns,
        "pares": pares,
    }

    caminho_json = PASTA_SAIDA / "avaliacao_detalhada.json"
    caminho_json.write_text(json.dumps(saida, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsalvo em {caminho_json}")

if __name__ == "__main__":
    main()