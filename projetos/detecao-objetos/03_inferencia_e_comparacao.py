import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any
from PIL import Image

DIR_DATASET_PADRAO = Path("outputs/wider_person_filtered")
DIR_PESOS_PADRAO = Path("weights")
DIR_SAIDA_PADRAO = Path("runs/baseline")

# IDs de pessoa considerados nas saídas dos modelos
COCO_PERSON_IDS = {0, 1}

def configurar_utf8_console() -> None:
    # configura a saída do console em UTF-8
    for stream in (sys.stdout, sys.stderr):
        reconfig = getattr(stream, "reconfigure", None)
        if callable(reconfig):
            try:
                reconfig(encoding="utf-8", errors="replace")
            except Exception:
                pass

def listar_imagens_split(dir_dataset: Path, split: str, limite: int | None = None) -> list[Path]:
    # localiza imagens do split nas estruturas suportadas
    candidatos = [
        dir_dataset / "images" / split,
        dir_dataset / split / "images",
    ]
    pasta_imgs = next((p for p in candidatos if p.exists()), None)
    if pasta_imgs is None:
        return []

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    arquivos = sorted(
        p for p in pasta_imgs.iterdir() if p.is_file() and p.suffix.lower() in exts
    )
    if limite is not None and limite > 0:
        arquivos = arquivos[:limite]
    return arquivos

def resolver_peso_yolo(dir_pesos: Path, peso_arg: str) -> Path:
    # direciona pesos sem caminho explícito para a pasta padrão
    caminho = Path(peso_arg)
    if caminho.is_absolute() or caminho.parent != Path("."):
        return caminho
    dir_pesos.mkdir(parents=True, exist_ok=True)
    return dir_pesos / caminho.name

def inferir_yolo26(
    imagens: list[Path],
    peso_path: Path,
    conf: float,
    iou: float,
    imgsz: int,
    device: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # executa inferência zero-shot com yolo26
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        return [], {
            "status": "ignorado",
            "motivo": f"ultralytics indisponível no ambiente: {exc}",
            "peso": str(peso_path),
        }

    t0 = time.perf_counter()
    modelo = YOLO(str(peso_path))
    predicoes: list[dict[str, Any]] = []
    total_caixas = 0

    for img_path in imagens:
        kwargs: dict[str, Any] = {
            "source": str(img_path),
            "conf": conf,
            "iou": iou,
            "imgsz": imgsz,
            "verbose": False,
        }
        if device:
            kwargs["device"] = device

        resultados = modelo.predict(**kwargs)
        dets_img: list[dict[str, Any]] = []

        for res in resultados:
            nomes = getattr(res, "names", {}) or {}
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue

            xyxy = boxes.xyxy.cpu().tolist()
            confs = boxes.conf.cpu().tolist()
            clss = boxes.cls.cpu().tolist()

            for box, score, cls_id in zip(xyxy, confs, clss):
                cls_int = int(cls_id)
                rotulo = str(nomes.get(cls_int, cls_int)).lower()
                # mantém apenas detecções da classe person
                if cls_int not in COCO_PERSON_IDS and "person" not in rotulo:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                dets_img.append(
                    {
                        "category_id": 0,
                        "label": "person",
                        "score": round(float(score), 5),
                        "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        "raw_class_id": cls_int,
                        "raw_label": rotulo,
                    }
                )

        total_caixas += len(dets_img)
        predicoes.append(
            {
                "image_id": img_path.stem,
                "file_name": img_path.name,
                "detections": dets_img,
            }
        )

    elapsed = time.perf_counter() - t0
    resumo = {
        "status": "ok",
        "modelo": "yolo26",
        "modo": "zero_shot",
        "peso": peso_path.as_posix(),
        "imagens_processadas": len(imagens),
        "total_deteccoes_person": total_caixas,
        "tempo_total_s": round(elapsed, 3),
        "ms_por_imagem": round((elapsed / max(1, len(imagens))) * 1000, 2),
    }
    return predicoes, resumo

def _extrair_deteccoes_rfdetr(raw_pred: Any, conf: float) -> list[dict[str, Any]]:
    # normaliza as saídas das diferentes versões do rfdetr
    dets: list[dict[str, Any]] = []
    if raw_pred is None:
        return dets

    xyxy = getattr(raw_pred, "xyxy", None)
    confs = getattr(raw_pred, "confidence", None)
    class_ids = getattr(raw_pred, "class_id", None)

    if xyxy is not None and confs is not None:
        xyxy_list = xyxy.tolist() if hasattr(xyxy, "tolist") else list(xyxy)
        conf_list = confs.tolist() if hasattr(confs, "tolist") else list(confs)
        cls_list = (
            class_ids.tolist()
            if class_ids is not None and hasattr(class_ids, "tolist")
            else (list(class_ids) if class_ids is not None else [1] * len(xyxy_list))
        )
        for box, score, cls_id in zip(xyxy_list, conf_list, cls_list):
            score_f = float(score)
            cls_int = int(cls_id)
            if score_f < conf:
                continue
            if cls_int not in COCO_PERSON_IDS:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            dets.append(
                {
                    "category_id": 0,
                    "label": "person",
                    "score": round(score_f, 5),
                    "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "raw_class_id": cls_int,
                    "raw_label": "person",
                }
            )
    return dets

def inferir_rfdetr(
    imagens: list[Path],
    peso_arg: str | None,
    dir_pesos: Path,
    conf: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # executa inferência zero-shot com rfdetr
    try:
        import rfdetr  # type: ignore
    except ImportError as exc:
        return [], {
            "status": "ignorado",
            "motivo": f"rfdetr indisponível no ambiente: {exc}",
            "peso": peso_arg or "default_pretrained",
        }

    t0 = time.perf_counter()
    modelo_cls = getattr(rfdetr, "RFDETRBase", None) or getattr(rfdetr, "RFDETRMedium", None)
    if modelo_cls is None:
        return [], {
            "status": "ignorado",
            "motivo": "classe RFDETRBase/RFDETRMedium não encontrada no pacote rfdetr",
            "peso": peso_arg or "default_pretrained",
        }

    peso_resolvido: str | None = None
    if peso_arg:
        p = resolver_peso_yolo(dir_pesos, peso_arg)
        peso_resolvido = p.as_posix()
        try:
            modelo = modelo_cls(pretrain_weights=str(p))
        except TypeError:
            modelo = modelo_cls()
    else:
        modelo = modelo_cls()

    predicoes: list[dict[str, Any]] = []
    total_caixas = 0

    for img_path in imagens:
        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")
            try:
                raw_pred = modelo.predict(im_rgb, threshold=conf)
            except TypeError:
                raw_pred = modelo.predict(im_rgb)

        dets_img = _extrair_deteccoes_rfdetr(raw_pred, conf=conf)
        total_caixas += len(dets_img)
        predicoes.append(
            {
                "image_id": img_path.stem,
                "file_name": img_path.name,
                "detections": dets_img,
            }
        )

    elapsed = time.perf_counter() - t0
    resumo = {
        "status": "ok",
        "modelo": "rfdetr",
        "modo": "zero_shot",
        "peso": peso_resolvido or "rfdetr_pretrained_default",
        "imagens_processadas": len(imagens),
        "total_deteccoes_person": total_caixas,
        "tempo_total_s": round(elapsed, 3),
        "ms_por_imagem": round((elapsed / max(1, len(imagens))) * 1000, 2),
    }
    return predicoes, resumo

def executar_comparacao(args: argparse.Namespace) -> Path:
    dir_saida: Path = args.dir_saida
    dir_saida.mkdir(parents=True, exist_ok=True)

    imagens = listar_imagens_split(args.dir_dataset, args.split, limite=args.limite_imagens)
    if not imagens:
        raise FileNotFoundError(
            f"Nenhuma imagem encontrada para o split '{args.split}' em '{args.dir_dataset}'."
        )

    modelos_ativos = {m.strip().lower() for m in args.modelos.split(",") if m.strip()}
    resumos_modelos: dict[str, Any] = {}

    if "yolo26" in modelos_ativos:
        peso_yolo = resolver_peso_yolo(args.dir_pesos, args.peso_yolo)
        preds_yolo, resumo_yolo = inferir_yolo26(
            imagens=imagens,
            peso_path=peso_yolo,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
        )
        resumos_modelos["yolo26"] = resumo_yolo
        if resumo_yolo.get("status") == "ok":
            (dir_saida / f"predicoes_yolo26_{args.split}.json").write_text(
                json.dumps(preds_yolo, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    if "rfdetr" in modelos_ativos:
        preds_rf, resumo_rf = inferir_rfdetr(
            imagens=imagens,
            peso_arg=args.peso_rfdetr,
            dir_pesos=args.dir_pesos,
            conf=args.conf,
        )
        resumos_modelos["rfdetr"] = resumo_rf
        if resumo_rf.get("status") == "ok":
            (dir_saida / f"predicoes_rfdetr_{args.split}.json").write_text(
                json.dumps(preds_rf, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    manifesto = {
        "etapa": "03_inferencia_e_comparacao",
        "modo": "zero_shot",
        "fine_tuning_aplicado": False,
        "split": args.split,
        "dataset_dir": args.dir_dataset.as_posix(),
        "pesos_dir": args.dir_pesos.as_posix(),
        "parametros": {
            "conf": args.conf,
            "iou": args.iou,
            "imgsz": args.imgsz,
            "limite_imagens": args.limite_imagens,
            "device": args.device or "auto",
        },
        "modelos": resumos_modelos,
    }

    manifesto_path = dir_saida / "manifesto_inferencia.json"
    manifesto_path.write_text(
        json.dumps(manifesto, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 62)
    print(f"BASELINE ZERO-SHOT ({args.split}) — RESUMO")
    print("=" * 62)
    for nome, info in resumos_modelos.items():
        status = info.get("status")
        if status == "ok":
            print(
                f"  {nome:<8} | ok | imgs={info['imagens_processadas']} | "
                f"person={info['total_deteccoes_person']} | "
                f"{info['ms_por_imagem']} ms/img | peso={info['peso']}"
            )
        else:
            print(f"  {nome:<8} | {status} | {info.get('motivo')}")
    print(f"manifesto: {manifesto_path.resolve()}")
    print("=" * 62)
    return manifesto_path

def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inferência e comparação zero-shot (YOLO26 e RF-DETR) no WIDER Person"
    )
    parser.add_argument("--split", choices=("val", "test", "train"), default="val")
    parser.add_argument("--modelos", default="yolo26,rfdetr", help="Lista separada por vírgula")
    parser.add_argument("--peso-yolo", default="yolo26n.pt", help="Arquivo em weights/ ou caminho")
    parser.add_argument("--peso-rfdetr", default=None, help="Opcional: .pth em weights/ ou pré-treino padrão")
    parser.add_argument("--dir-dataset", type=Path, default=DIR_DATASET_PADRAO)
    parser.add_argument("--dir-pesos", type=Path, default=DIR_PESOS_PADRAO)
    parser.add_argument("--dir-saida", type=Path, default=DIR_SAIDA_PADRAO)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--limite-imagens", type=int, default=None, help="Limita N imagens para teste rápido")
    parser.add_argument("--device", default=None, help="Ex.: cpu, 0")
    return parser

if __name__ == "__main__":
    configurar_utf8_console()
    args = criar_parser().parse_args()
    executar_comparacao(args)