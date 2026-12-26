import argparse
import json
import sys
from pathlib import Path
from typing import Any
from PIL import Image

DIR_DATASET_PADRAO = Path("outputs/wider_person_filtered")
DIR_BASELINE_PADRAO = Path("runs/baseline")

def configurar_utf8_console() -> None:
    # configura a codificação do console
    for stream in (sys.stdout, sys.stderr):
        reconfig = getattr(stream, "reconfigure", None)
        if callable(reconfig):
            try:
                reconfig(encoding="utf-8", errors="replace")
            except Exception:
                pass

def formatar_rotulo_ap(iou_thresh: float) -> str:
    # formata o rótulo da métrica de acordo com o limiar de IoU (ex.: 0.50 -> AP@50)
    pct = round(iou_thresh * 100)
    if abs(iou_thresh * 100 - pct) < 1e-6:
        return f"AP@{pct}"
    return f"AP@{iou_thresh:.2f}"

def iou_xyxy(a: list[float], b: list[float]) -> float:
    # calcula a interseção sobre união entre duas caixas
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0

def carregar_gt_coco(dir_dataset: Path, split: str) -> dict[str, list[list[float]]]:
    # carrega as anotações COCO em coordenadas xyxy
    coco_path = dir_dataset / "coco" / split / "_annotations.coco.json"
    if not coco_path.exists():
        return {}

    dados = json.loads(coco_path.read_text(encoding="utf-8"))
    id_to_stem: dict[int, str] = {}
    for img in dados.get("images", []):
        stem = Path(img.get("file_name", "")).stem
        if stem:
            id_to_stem[int(img["id"])] = stem

    gt_por_stem: dict[str, list[list[float]]] = {s: [] for s in id_to_stem.values()}
    for ann in dados.get("annotations", []):
        stem = id_to_stem.get(int(ann.get("image_id", -1)))
        if stem is None:
            continue
        x, y, w, h = [float(v) for v in ann.get("bbox", [0, 0, 0, 0])]
        gt_por_stem[stem].append([x, y, x + w, y + h])

    return gt_por_stem

def carregar_gt_yolo(dir_dataset: Path, split: str) -> dict[str, list[list[float]]]:
    # reconstrói as caixas a partir das anotações YOLO
    lbl_dir = dir_dataset / "labels" / split
    img_dir = dir_dataset / "images" / split
    if not lbl_dir.exists() or not img_dir.exists():
        return {}

    gt_por_stem: dict[str, list[list[float]]] = {}
    for lbl_file in sorted(lbl_dir.glob("*.txt")):
        stem = lbl_file.stem
        img_file = img_dir / f"{stem}.jpg"
        if not img_file.exists():
            continue
        with Image.open(img_file) as im:
            larg, alt = im.size

        boxes: list[list[float]] = []
        for linha in lbl_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            partes = linha.split()
            if len(partes) < 5:
                continue
            _, xc, yc, w, h = [float(v) for v in partes[:5]]
            x1 = (xc - w / 2.0) * larg
            y1 = (yc - h / 2.0) * alt
            x2 = (xc + w / 2.0) * larg
            y2 = (yc + h / 2.0) * alt
            boxes.append([x1, y1, x2, y2])
        gt_por_stem[stem] = boxes

    return gt_por_stem

def calcular_ap_iou(
    preds_por_stem: dict[str, list[dict[str, Any]]],
    gt_por_stem: dict[str, list[list[float]]],
    iou_thresh: float = 0.50,
) -> float:
    # calcula AP com o limiar de IoU informado
    total_gt = sum(len(gt_por_stem.get(s, [])) for s in preds_por_stem)
    if total_gt == 0:
        return 0.0

    candidatos: list[tuple[str, float, list[float]]] = []
    for stem, dets in preds_por_stem.items():
        for d in dets:
            candidatos.append((stem, float(d.get("score", 0.0)), d["bbox_xyxy"]))

    candidatos.sort(key=lambda x: x[1], reverse=True)
    casados: dict[str, set[int]] = {s: set() for s in preds_por_stem}

    tps: list[int] = []
    fps: list[int] = []

    for stem, _, box_p in candidatos:
        gts = gt_por_stem.get(stem, [])
        melhor_iou = 0.0
        melhor_idx = -1
        for idx, box_g in enumerate(gts):
            if idx in casados[stem]:
                continue
            val = iou_xyxy(box_p, box_g)
            if val > melhor_iou:
                melhor_iou = val
                melhor_idx = idx

        if melhor_iou >= iou_thresh and melhor_idx >= 0:
            casados[stem].add(melhor_idx)
            tps.append(1)
            fps.append(0)
        else:
            tps.append(0)
            fps.append(1)

    if not tps:
        return 0.0

    acc_tp = 0
    acc_fp = 0
    recalls: list[float] = []
    precisions: list[float] = []
    for tp, fp in zip(tps, fps):
        acc_tp += tp
        acc_fp += fp
        recalls.append(acc_tp / total_gt)
        precisions.append(acc_tp / max(1, acc_tp + acc_fp))

    # aplica o envelope de precisão
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return ap

def avaliar_modelo(
    modelo: str,
    preds_path: Path,
    gt_por_stem: dict[str, list[list[float]]],
    iou_thresh: float,
    score_min: float,
) -> dict[str, Any]:
    registros = json.loads(preds_path.read_text(encoding="utf-8"))
    preds_por_stem: dict[str, list[dict[str, Any]]] = {}

    for item in registros:
        stem = str(item["image_id"])
        dets = [
            d for d in item.get("detections", []) if float(d.get("score", 0.0)) >= score_min
        ]
        preds_por_stem[stem] = dets

    tp_total = 0
    fp_total = 0
    fn_total = 0
    ious_tp: list[float] = []

    for stem, dets in preds_por_stem.items():
        gts = gt_por_stem.get(stem, [])
        usados_gt: set[int] = set()
        dets_ord = sorted(dets, key=lambda x: float(x.get("score", 0.0)), reverse=True)

        for d in dets_ord:
            melhor_iou = 0.0
            melhor_idx = -1
            for idx, g in enumerate(gts):
                if idx in usados_gt:
                    continue
                val = iou_xyxy(d["bbox_xyxy"], g)
                if val > melhor_iou:
                    melhor_iou = val
                    melhor_idx = idx
            if melhor_iou >= iou_thresh and melhor_idx >= 0:
                usados_gt.add(melhor_idx)
                tp_total += 1
                ious_tp.append(melhor_iou)
            else:
                fp_total += 1

        fn_total += max(0, len(gts) - len(usados_gt))

    precision = tp_total / max(1, tp_total + fp_total)
    recall = tp_total / max(1, tp_total + fn_total)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    ap_valor = calcular_ap_iou(preds_por_stem, gt_por_stem, iou_thresh=iou_thresh)
    iou_medio_tp = (sum(ious_tp) / len(ious_tp)) if ious_tp else 0.0
    rotulo_ap = formatar_rotulo_ap(iou_thresh)

    resultado: dict[str, Any] = {
        "modelo": modelo,
        "modo_avaliacao": "zero_shot_sem_fine_tuning",
        "imagens_avaliadas": len(preds_por_stem),
        "gt_boxes_avaliadas": sum(len(gt_por_stem.get(s, [])) for s in preds_por_stem),
        "pred_boxes_avaliadas": tp_total + fp_total,
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "ap_metrica": rotulo_ap,
        "ap": round(ap_valor, 4),
        "iou_medio_tp": round(iou_medio_tp, 4),
        "iou_thresh": iou_thresh,
        "score_min": score_min,
    }
    # mantém a chave legada ap50 apenas quando o limiar for de fato 0.50
    if abs(iou_thresh - 0.50) < 1e-6:
        resultado["ap50"] = round(ap_valor, 4)
    return resultado

def executar_avaliacao(args: argparse.Namespace) -> Path:
    manifesto_path = args.dir_baseline / "manifesto_inferencia.json"
    if not manifesto_path.exists():
        raise FileNotFoundError(f"Manifesto não encontrado: {manifesto_path}")

    manifesto = json.loads(manifesto_path.read_text(encoding="utf-8"))
    split = args.split or manifesto.get("split", "val")

    if split == "test":
        raise ValueError(
            "Split 'test' não possui ground truth público no WIDER Person; use --split val "
            "para o 04 e reserve o test para o 05_analise_qualitativa.py."
        )

    gt_por_stem = carregar_gt_coco(args.dir_dataset, split)
    if not gt_por_stem:
        gt_por_stem = carregar_gt_yolo(args.dir_dataset, split)
    if not gt_por_stem:
        raise FileNotFoundError(f"Ground truth não encontrado para '{split}' em {args.dir_dataset}")

    resultados: dict[str, Any] = {}
    modelos_info = manifesto.get("modelos", {})

    for modelo, info in modelos_info.items():
        if info.get("status") != "ok":
            continue
        preds_path = args.dir_baseline / f"predicoes_{modelo}_{split}.json"
        if not preds_path.exists():
            continue
        resultados[modelo] = avaliar_modelo(
            modelo=modelo,
            preds_path=preds_path,
            gt_por_stem=gt_por_stem,
            iou_thresh=args.iou_thresh,
            score_min=args.score_min,
        )

    rotulo_ap = formatar_rotulo_ap(args.iou_thresh)
    relatorio = {
        "etapa": "04_avaliar_metricas",
        "modo": "zero_shot",
        "fine_tuning_aplicado": False,
        "aviso_metodologico": (
            "Métricas calculadas sobre predições zero-shot (sem fine-tuning no WIDER Person). "
            "Refletem apenas o subconjunto presente nos arquivos de predição de runs/baseline/."
        ),
        "split": split,
        "iou_thresh": args.iou_thresh,
        "ap_metrica": rotulo_ap,
        "modelos": resultados,
    }

    if abs(args.iou_thresh - 0.50) < 1e-6:
        nome_arquivo = f"metricas_zero_shot_{split}.json"
    else:
        sufixo_iou = str(round(args.iou_thresh * 100))
        nome_arquivo = f"metricas_zero_shot_{split}_iou{sufixo_iou}.json"

    saida_json = args.dir_baseline / nome_arquivo
    saida_json.write_text(json.dumps(relatorio, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"AVALIAÇÃO ZERO-SHOT (SEM FINE-TUNING) — SPLIT: {split} ({rotulo_ap})")
    print("=" * 72)
    print(f"{'modelo':<10} {'imgs':>5} {'TP':>6} {'FP':>6} {'FN':>6} {'P':>7} {'R':>7} {'F1':>7} {rotulo_ap:>7}")
    print("-" * 72)
    for nome, m in resultados.items():
        print(
            f"{nome:<10} {m['imagens_avaliadas']:>5} {m['tp']:>6} {m['fp']:>6} {m['fn']:>6} "
            f"{m['precision']:>7.4f} {m['recall']:>7.4f} {m['f1']:>7.4f} {m['ap']:>7.4f}"
        )
    print(f"salvo em: {saida_json.resolve()}")
    print("=" * 72)
    return saida_json

def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Avaliação zero-shot do baseline (sem fine-tuning)")
    parser.add_argument("--dir-dataset", type=Path, default=DIR_DATASET_PADRAO)
    parser.add_argument("--dir-baseline", type=Path, default=DIR_BASELINE_PADRAO)
    parser.add_argument("--split", choices=("val", "train", "test"), default=None)
    parser.add_argument("--iou-thresh", type=float, default=0.50)
    parser.add_argument("--score-min", type=float, default=0.25)
    return parser

if __name__ == "__main__":
    configurar_utf8_console()
    args = criar_parser().parse_args()
    executar_avaliacao(args)