from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE_DIR = Path(__file__).resolve().parent

DIR_DATASET = BASE_DIR / "outputs/wider_person_filtered"
DIR_BASELINE = BASE_DIR / "runs/baseline"
DIR_EXTRA = BASE_DIR / "outputs/anotacao_extra"
EXTENSOES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
MODELOS = ("yolo26", "rfdetr")
CORES = {"GT": (46, 204, 113), "YOLO26": (52, 152, 219), "RF-DETR": (243, 156, 18)}

def configurar_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfig = getattr(stream, "reconfigure", None)
        if callable(reconfig):
            try:
                reconfig(encoding="utf-8", errors="replace")
            except Exception:
                pass

@dataclass
class CacheDims:
    _cache: dict[Path, tuple[int, int] | None] = field(default_factory=dict)
    corrompidas: list[str] = field(default_factory=list)
    _vistas: set[str] = field(default_factory=set)

    def get(self, p: Path | None) -> tuple[int, int] | None:
        if p is None:
            return None
        try:
            r = p.resolve()
        except OSError:
            return None
        if r in self._cache:
            return self._cache[r]
        if not r.is_file():
            self._cache[r] = None
            return None
        try:
            with Image.open(r) as im:
                w, h = ImageOps.exif_transpose(im).size
                if w <= 0 or h <= 0:
                    raise ValueError
                self._cache[r] = (int(w), int(h))
                return self._cache[r]
        except Exception:
            self._cache[r] = None
            if r.as_posix() not in self._vistas:
                self._vistas.add(r.as_posix())
                self.corrompidas.append(r.as_posix())
            return None

@dataclass
class GTData:
    boxes: dict[str, list[list[float]]] = field(default_factory=dict)
    chaves: set[str] = field(default_factory=set)
    dims: dict[str, tuple[int, int]] = field(default_factory=dict)
    probs_dim: list[str] = field(default_factory=list)
    dups: list[str] = field(default_factory=list)
    corrigidas: int = 0
    invalidas: int = 0
    avisos: list[str] = field(default_factory=list)
    estado: str = "ausente"

def norm_key(val: str, split: str) -> str:
    t = val.strip().replace("\\", "/")
    t = t[7:] if t.startswith("images/") else t.removeprefix("./")
    for s in ("train/", "val/", "test/"):
        if t.startswith(s):
            split, t = s[:-1], t[len(s) :]
            break
    p = Path(t)
    rel = ((p.parent / p.stem).as_posix() if p.parent != Path(".") else p.stem).strip("/")
    return f"{split}/{rel}" if rel else split

def valid_score(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None

def norm_xyxy(
    x1: float, y1: float, x2: float, y2: float, w: int | None = None, h: int | None = None
) -> tuple[list[float] | None, bool]:
    if not all(math.isfinite(c) for c in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None, False
    if w is None or h is None or w <= 0 or h <= 0:
        return [x1, y1, x2, y2], False
    wf, hf = float(w), float(h)
    clamp = lambda v, lim: 0.0 if v < 0.0 else (lim if v > lim else v)
    xc1, yc1, xc2, yc2 = clamp(x1, wf), clamp(y1, hf), clamp(x2, wf), clamp(y2, hf)
    if xc2 <= xc1 or yc2 <= yc1:
        return None, False
    return [xc1, yc1, xc2, yc2], (xc1, yc1, xc2, yc2) != (x1, y1, x2, y2)

def valid_bbox(box: Any, w: int | None = None, h: int | None = None) -> tuple[list[float] | None, bool]:
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None, False
    try:
        return norm_xyxy(float(box[0]), float(box[1]), float(box[2]), float(box[3]), w, h)
    except (TypeError, ValueError):
        return None, False

def iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

def index_imgs(base: Path, split: str) -> tuple[dict[str, Path], list[str]]:
    idx, conflicts = {}, []
    if not base.is_dir():
        return idx, conflicts
    for root in (base / "images" / split, base / split / "images", base / split, base):
        if not root.is_dir():
            continue
        for dp, dns, fns in os.walk(str(root)):
            dns[:] = sorted(d for d in dns if not d.startswith("."))
            for fn in sorted(fns):
                if Path(fn).suffix.lower() not in EXTENSOES:
                    continue
                p = Path(dp) / fn
                rel = p.relative_to(root).as_posix() if p.is_relative_to(root) else fn
                k = norm_key(rel, split)
                if k not in idx:
                    idx[k] = p
                elif idx[k].resolve() != p.resolve():
                    conflicts.append(f"{k}: {idx[k].as_posix()} vs {p.as_posix()}")
    return idx, conflicts

def read_json(p: Path) -> tuple[Any, str | None]:
    try:
        return json.loads(p.read_text(encoding="utf-8")), None
    except Exception as exc:
        return None, f"{p.name}: {exc}"

def write_atomic(target: Path, fn) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    sufixo = target.suffix or ".tmp"
    fd, tmp = tempfile.mkstemp(
        prefix=f".{target.stem}.",
        suffix=f"{sufixo}.tmp",
        dir=str(target.parent),
    )
    os.close(fd)
    tp = Path(tmp)
    try:
        fn(tp)
        # troca atômica evita JSON/PNG truncado se o processo cair
        os.replace(tp, target)
    except Exception:
        tp.unlink(missing_ok=True)
        raise

def load_font(size: int) -> ImageFont.ImageFont:
    for p in (
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ):
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                pass
    return ImageFont.load_default()

def _score_span(dets: list[dict[str, Any]]) -> str:
    if not dets:
        return "-"
    vals = [float(d["score"]) for d in dets]
    return f"{min(vals):.2f}-{max(vals):.2f}"

def load_coco(path: Path, split: str, imgs: dict[str, Path], cache: CacheDims) -> GTData:
    gt = GTData()
    if not path.is_file():
        return gt
    data, err = read_json(path)
    if err or not isinstance(data, dict) or not isinstance(data.get("images"), list):
        gt.estado = "invalido"
        gt.avisos.append(err or f"COCO inválido: {path.name}")
        return gt
    id_map, dups = {}, set()
    for im in data["images"]:
        if not isinstance(im, dict) or "id" not in im:
            continue
        try:
            iid = int(im["id"])
        except (TypeError, ValueError):
            continue
        fn = str(im.get("file_name") or "").strip()
        if not fn:
            continue
        k = norm_key(fn, split)
        if k in gt.chaves:
            dups.add(k)
        id_map[iid] = k
        gt.chaves.add(k)
        gt.boxes.setdefault(k, [])
        dims = cache.get(imgs.get(k))
        if dims:
            gt.dims[k] = dims
            wc, hc = int(im.get("width") or 0), int(im.get("height") or 0)
            if wc > 0 and hc > 0 and (wc, hc) != dims:
                gt.probs_dim.append(f"{k}: COCO=({wc}x{hc}) vs img=({dims[0]}x{dims[1]})")
    gt.dups = sorted(dups)
    for ann in data.get("annotations") or []:
        if not isinstance(ann, dict):
            continue
        try:
            crowd = int(ann.get("iscrowd") or 0)
        except (TypeError, ValueError):
            crowd = 0
            gt.avisos.append(f"iscrowd inválido id={ann.get('id')}")
        if crowd == 1:
            continue
        try:
            k = id_map.get(int(ann.get("image_id", -1)))
        except (TypeError, ValueError):
            continue
        if not k or not isinstance(ann.get("bbox"), (list, tuple)) or len(ann["bbox"]) < 4:
            continue
        x, y, w, h = (float(v) for v in ann["bbox"][:4])
        dw, dh = gt.dims.get(k, (None, None))
        box, corr = norm_xyxy(x, y, x + w, y + h, dw, dh) if w > 0 and h > 0 else (None, False)
        if box is None:
            gt.invalidas += 1
        else:
            gt.corrigidas += int(corr)
            gt.boxes[k].append(box)
    gt.estado = "vazio" if sum(len(v) for v in gt.boxes.values()) == 0 else "valido"
    return gt

def load_preds(
    base: Path,
    split: str,
    score_min: float,
    idx_ds: dict[str, Path],
    idx_ex: dict[str, Path],
    cache: CacheDims,
):
    preds, models, imgs_n, inv_m, corr_m, dup_m, avisos = {}, [], {}, {}, {}, {}, []
    for m in MODELOS:
        p = base / f"predicoes_{m}_{split}.json"
        if not p.is_file():
            avisos.append(f"ausente: {p.name}")
            continue
        rows, err = read_json(p)
        if err or not isinstance(rows, list):
            avisos.append(err or f"formato inválido: {p.name}")
            continue
        mapa, inv, corr, dups = {}, 0, 0, set()
        for row in rows:
            if not isinstance(row, dict):
                inv += 1
                continue
            ref = str(row.get("file_name") or row.get("relative_path") or row.get("image_id") or "").strip()
            if not ref:
                inv += 1
                continue
            k = norm_key(ref, split)
            if k in mapa:
                dups.add(k)
            dims = cache.get(idx_ds.get(k) or idx_ex.get(k))
            dets = []
            for d in row.get("detections") or []:
                sc = valid_score(d.get("score")) if isinstance(d, dict) else None
                box, c = valid_bbox(d.get("bbox_xyxy"), *(dims or (None, None))) if sc is not None else (None, False)
                if sc is None or box is None:
                    inv += 1
                    continue
                corr += int(c)
                if sc >= score_min:
                    dets.append({**d, "score": sc, "bbox_xyxy": box})
            dets.sort(key=lambda x: (-x["score"], *x["bbox_xyxy"][:4]))
            mapa[k] = dets
        preds[m] = mapa
        models.append(m)
        imgs_n[m] = len(mapa)
        inv_m[m] = inv
        corr_m[m] = corr
        dup_m[m] = sorted(dups)
    return preds, models, imgs_n, inv_m, corr_m, dup_m, avisos

def match_1to1(preds: list[dict[str, Any]], gts: list[list[float]], iou_th: float) -> tuple[int, int, int]:
    if not preds:
        return 0, 0, len(gts)
    if not gts:
        return 0, len(preds), 0
    used, tp, fp = set(), 0, 0
    for d in sorted(preds, key=lambda x: (-x["score"], *x["bbox_xyxy"][:4])):
        best_i, best_j = -1.0, -1
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = iou(d["bbox_xyxy"], g)
            if v > best_i or (math.isclose(v, best_i, abs_tol=1e-9) and (best_j == -1 or j < best_j)):
                best_i, best_j = v, j
        if best_i >= iou_th and best_j >= 0:
            used.add(best_j)
            tp += 1
        else:
            fp += 1
    return tp, fp, len(gts) - len(used)

def prf1(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

def save_panel(
    split: str,
    casos: list[dict],
    imgs: dict[str, Path],
    cache: CacheDims,
    preds: dict,
    gt_boxes: dict,
    out_png: Path,
    tem_gt: bool,
    models: list[str],
    origem: str,
) -> list[str]:
    avisos = []
    cols = (["GT"] if tem_gt else []) + [
        "YOLO26" if m == "yolo26" else "RF-DETR" for m in models
    ] or ["YOLO26", "RF-DETR"]

    cw, ch, pad, bh, rh = 560, 340, 16, 84, 42
    canvas_w = pad + len(cols) * (cw + pad)
    canvas_h = bh + len(casos) * (rh + ch + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 25))
    draw = ImageDraw.Draw(canvas)

    f_title = load_font(24)
    f_sub = load_font(16)
    f_row = load_font(17)
    f_tag = load_font(16)

    banner_txt = (
        f"Zero-Shot ({split})  |  GT: verde  |  YOLO26: azul  |  RF-DETR: laranja"
        if tem_gt
        else f"Inspeção Visual Sem GT ({split})  |  YOLO26: azul  |  RF-DETR: laranja"
    )
    sub_txt = (
        f"Origem GT: {origem}  |  Métricas 1:1 são complementares (AP/mAP oficial na etapa COCO)"
        if tem_gt
        else "Sem benchmark oficial (consenso visual não comprova acurácia)"
    )
    draw.text((pad, 12), banner_txt, fill=(242, 246, 252), font=f_title)
    draw.text((pad, 46), sub_txt, fill=(195, 206, 222), font=f_sub)

    for r_i, c in enumerate(casos):
        k = c["image_id"]
        y_top = bh + r_i * (rh + ch + pad)
        draw.rectangle([pad, y_top, canvas_w - pad, y_top + rh], fill=(32, 36, 44))

        yd = preds.get("yolo26", {}).get(k, [])
        rd = preds.get("rfdetr", {}).get(k, [])
        if tem_gt:
            meta = (
                f"#{r_i+1} {k} [{c['cat']}]  GT={len(gt_boxes.get(k, []))}  "
                f"Y={c['y_cnt']}(FP={c['yolo_fp']},FN={c['yolo_fn']},s={_score_span(yd)})  "
                f"R={c['r_cnt']}(FP={c['rfdetr_fp']},FN={c['rfdetr_fn']},s={_score_span(rd)})"
            )
        else:
            meta = (
                f"#{r_i+1} {k} [{c['cat']}]  sem GT  "
                f"Y={c['y_cnt']}(s={_score_span(yd)})  R={c['r_cnt']}(s={_score_span(rd)})"
            )
        draw.text((pad + 10, y_top + 10), meta, fill=(235, 240, 248), font=f_row)

        p = imgs.get(k)
        if not p or not cache.get(p):
            avisos.append(f"imagem ausente/corrompida no painel: {k}")
            continue

        with Image.open(p) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        sc = min(cw / rgb.width, ch / rgb.height)
        nw, nh = max(1, int(rgb.width * sc)), max(1, int(rgb.height * sc))
        res = rgb.resize((nw, nh), Image.Resampling.LANCZOS)

        for c_i, col in enumerate(cols):
            xl, yi = pad + c_i * (cw + pad), y_top + rh
            draw.rectangle([xl, yi, xl + cw, yi + ch], fill=(26, 29, 36))
            ox, oy = xl + (cw - nw) // 2, yi + (ch - nh) // 2
            canvas.paste(res, (ox, oy))

            boxes = (
                gt_boxes.get(k, [])
                if col == "GT"
                else [d["bbox_xyxy"] for d in (yd if col == "YOLO26" else rd)]
            )
            cor = CORES.get(col, (220, 220, 220))
            esp = 1 if len(boxes) >= 35 else 2
            for b in boxes:
                bv, _ = valid_bbox(b, rgb.width, rgb.height)
                if bv:
                    draw.rectangle(
                        [ox + bv[0] * sc, oy + bv[1] * sc, ox + bv[2] * sc, oy + bv[3] * sc],
                        outline=cor,
                        width=esp,
                    )

            tag = f"{col} ({len(boxes)})"
            tb = draw.textbbox((0, 0), tag, font=f_tag)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            draw.rectangle([xl + 8, yi + 8, xl + 20 + tw, yi + 16 + th], fill=(16, 18, 22))
            draw.text((xl + 14, yi + 11), tag, fill=cor, font=f_tag)

    write_atomic(out_png, lambda tp: canvas.save(tp, format="PNG", dpi=(150, 150)))
    return avisos

def out_paths(dir_q: Path, split: str, iou_th: float, score_min: float) -> tuple[Path, Path]:
    png, js = dir_q / f"painel_erros_{split}.png", dir_q / f"resumo_qualitativo_{split}.json"
    if js.is_file():
        ant, err = read_json(js)
        thr = ant.get("thresholds", {}) if (not err and isinstance(ant, dict)) else {}
        try:
            if abs(float(thr["iou_thresh"]) - iou_th) < 1e-9 and abs(float(thr["score_min"]) - score_min) < 1e-9:
                return png, js
        except Exception:
            pass
    # sufixo evita sobrescrever resumo gerado com outros limiares
    sig = hashlib.sha1(f"{split}:{iou_th:.4f}:{score_min:.4f}".encode()).hexdigest()[:6]
    return dir_q / f"painel_erros_{split}_{sig}.png", dir_q / f"resumo_qualitativo_{split}_{sig}.json"

def main(args: argparse.Namespace) -> None:
    cache = CacheDims()
    man_path = args.dir_baseline / "manifesto_inferencia.json"
    man, err_m = read_json(man_path) if man_path.is_file() else ({}, None)
    split = args.split or str((man or {}).get("split") or "val")
    idx_ds, conf_ds = index_imgs(args.dir_dataset, split)
    idx_ex, conf_ex = index_imgs(args.dir_anotacao_extra, split)
    idx_all = {**idx_ex, **idx_ds}

    coco_pub = args.dir_dataset / "coco" / split / "_annotations.coco.json"
    gt_pub = load_coco(coco_pub, split, idx_ds, cache) if (split != "test" and coco_pub.is_file()) else GTData()
    preds, models, imgs_n, inv_m, corr_m, dup_m, avisos = load_preds(
        args.dir_baseline, split, args.score_min, idx_ds, idx_ex, cache
    )
    if err_m:
        avisos.append(err_m)

    gt_ok = split != "test" and gt_pub.estado in ("valido", "vazio") and bool(gt_pub.chaves)
    keys = sorted({k for m in preds.values() for k in m})
    totals = {m: [0, 0, 0, 0] for m in models}
    casos = []

    for k in keys:
        yd, rd = preds.get("yolo26", {}).get(k, []), preds.get("rfdetr", {}).get(k, [])
        has_gt = gt_ok and k in gt_pub.chaves
        gbox = gt_pub.boxes.get(k, []) if has_gt else []
        yt = rt = (None, None, None)
        if has_gt:
            for m, dets in (("yolo26", yd), ("rfdetr", rd)):
                if m in preds:
                    t, f, n = match_1to1(dets, gbox, args.iou_thresh)
                    totals[m][0] += 1
                    totals[m][1] += t
                    totals[m][2] += f
                    totals[m][3] += n
                    if m == "yolo26":
                        yt = (t, f, n)
                    else:
                        rt = (t, f, n)
        diff = abs(len(rd) - len(yd))
        err_sum = sum(x or 0 for x in (*yt, *rt))
        cat = (
            "hipotese_erro"
            if (has_gt and (yt[1] or 0) + (yt[2] or 0) + (rt[1] or 0) + (rt[2] or 0) > 0)
            else ("divergencia_sem_gt" if not has_gt and diff >= 2 else "inspecao")
        )
        casos.append({
            "image_id": k,
            "cat": cat,
            "prio": err_sum + 0.3 * diff,
            "y_cnt": len(yd),
            "r_cnt": len(rd),
            "yolo_tp": yt[0],
            "yolo_fp": yt[1],
            "yolo_fn": yt[2],
            "rfdetr_tp": rt[0],
            "rfdetr_fp": rt[1],
            "rfdetr_fn": rt[2],
        })

    casos.sort(key=lambda x: (-x["prio"], x["image_id"]))
    top = casos[: args.top_k]
    png_p, js_p = out_paths(args.dir_baseline / "qualitativo", split, args.iou_thresh, args.score_min)
    if not args.sem_painel and top:
        avisos.extend(
            save_panel(
                split,
                top,
                idx_all,
                cache,
                preds,
                gt_pub.boxes if gt_ok else {},
                png_p,
                gt_ok,
                models,
                coco_pub.as_posix() if gt_ok else "sem_gt",
            )
        )

    resumo = {
        "etapa": "05_analise_qualitativa",
        "modo": "zero_shot",
        "fine_tuning_aplicado": False,
        "split": split,
        "modelos_efetivamente_avaliados": models,
        "thresholds": {"score_min": args.score_min, "iou_thresh": args.iou_thresh},
        "cobertura": {
            "dataset": len(idx_ds),
            "extra": len(idx_ex),
            "gt_estado": gt_pub.estado,
            "preditas_por_modelo": imgs_n,
            "avaliadas_oficial_por_modelo": {m: v[0] for m, v in totals.items() if gt_ok},
        },
        "inconsistencias": {
            "conflitos_ds": conf_ds,
            "conflitos_ex": conf_ex,
            "corrompidas": cache.corrompidas,
            "probs_dim": gt_pub.probs_dim,
            "dups_coco": gt_pub.dups,
            "dups_preds": dup_m,
            "invalidas_preds": inv_m,
            "corrigidas_borda": corr_m,
        },
        "resultados_oficiais": {
            "benchmark_oficial": gt_ok,
            "modelos": {
                m: {"imgs": v[0], "tp": v[1], "fp": v[2], "fn": v[3], **prf1(v[1], v[2], v[3])}
                for m, v in totals.items()
                if gt_ok and v[0] > 0
            },
        },
        "resultados_complementares": {"benchmark_oficial": False, "finalidade": "auditoria_manual_nao_oficial"},
        "top_casos": top,
        "painel_png": png_p.as_posix() if (not args.sem_painel and top) else None,
        "avisos_tecnicos": avisos + gt_pub.avisos,
    }
    write_atomic(js_p, lambda tp: tp.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8"))
    print(f"OK | split={split} | modelos={models} | json={js_p.resolve()}")

if __name__ == "__main__":
    configurar_utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir-dataset", type=Path, default=DIR_DATASET)
    parser.add_argument("--dir-baseline", type=Path, default=DIR_BASELINE)
    parser.add_argument("--dir-anotacao-extra", type=Path, default=DIR_EXTRA)
    parser.add_argument("--split", choices=("val", "train", "test"), default=None)
    parser.add_argument("--iou-thresh", type=float, default=0.50)
    parser.add_argument("--score-min", type=float, default=0.25)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--sem-painel", action="store_true")
    main(parser.parse_args())