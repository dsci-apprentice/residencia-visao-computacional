from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

DIR_DATASET = Path("outputs/wider_person_filtered")
DIR_SAIDA = Path("runs/ft_pilot/rfdetr")

def _garantir_link_ou_copia_arquivo(origem: Path, destino: Path) -> None:
    # usa hardlink/cópia por arquivo para manter imagens na raiz do split sem copiar pasta inteira
    if destino.exists() or destino.is_symlink():
        return
    try:
        os.link(origem, destino)
        return
    except OSError:
        pass
    shutil.copy2(origem, destino)

def _montar_split_rfdetr(imgs_src: Path, split_dir: Path, json_src: Path) -> None:
    # rfdetr espera _annotations.coco.json e as imagens lado a lado no mesmo diretório
    split_dir.mkdir(parents=True, exist_ok=True)
    alvo_json = split_dir / "_annotations.coco.json"
    alvo_json.write_text(json_src.read_text(encoding="utf-8"), encoding="utf-8")

    dados = json.loads(alvo_json.read_text(encoding="utf-8"))
    nomes = {Path(im["file_name"]).name for im in dados.get("images", []) if im.get("file_name")}
    for nome in nomes:
        origem = imgs_src / nome
        if origem.is_file():
            _garantir_link_ou_copia_arquivo(origem, split_dir / nome)

def _hash_coco(caminho: Path) -> str:
    # gera hash curto para rastrear o recorte exato no manifesto
    return hashlib.sha256(caminho.read_bytes()).hexdigest()[:12]

def _auditar_paridade_yolo(dir_saida: Path, coco_train: Path, coco_val: Path) -> tuple[bool, str]:
    # compara stems do recorte rf-detr com o split_manifest do yolo26 na rodada irmã
    candidatos = [
        dir_saida.parent / "yolo26" / "pilot_lists" / "split_manifest.json",
        dir_saida / "pilot_lists" / "split_manifest.json",
    ]
    manifest_yolo = next((p for p in candidatos if p.is_file()), None)
    if manifest_yolo is None:
        return False, "split_manifest_yolo_ausente"

    y_data = json.loads(manifest_yolo.read_text(encoding="utf-8"))
    y_train = set(y_data.get("train_stems", []))
    y_val = set(y_data.get("val_stems", []))

    r_train_json = json.loads(coco_train.read_text(encoding="utf-8"))
    r_val_json = json.loads(coco_val.read_text(encoding="utf-8"))
    r_train = {Path(im["file_name"]).stem for im in r_train_json.get("images", []) if im.get("file_name")}
    r_val = {Path(im["file_name"]).stem for im in r_val_json.get("images", []) if im.get("file_name")}

    if y_train == r_train and y_val == r_val:
        return True, "stems_identicos_train_e_val"
    return False, f"divergencia_stems(train={len(y_train^r_train)},val={len(y_val^r_val)})"

def preparar_coco_piloto(dir_dataset: Path, dir_saida: Path, split: str, limite: int | None, seed: int) -> Path:
    # gera subset coco leve dentro de runs/ft_pilot sem tocar no dataset base
    src = dir_dataset / "coco" / split / "_annotations.coco.json"
    if not src.is_file():
        raise FileNotFoundError(f"COCO não encontrado: {src}")

    dados = json.loads(src.read_text(encoding="utf-8"))
    imgs = list(dados.get("images", []))
    if limite and limite > 0 and limite < len(imgs):
        rng = random.Random(seed)
        imgs = rng.sample(imgs, limite)

    ids_ok = {int(im["id"]) for im in imgs if "id" in im}
    anns = [a for a in dados.get("annotations", []) if int(a.get("image_id", -1)) in ids_ok]

    out_dir = dir_saida / "coco_pilot" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "_annotations.coco.json"
    out_json.write_text(
        json.dumps(
            {
                "images": imgs,
                "annotations": anns,
                "categories": dados.get("categories") or [{"id": 0, "name": "person", "supercategory": "person"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return out_json

def _campos_train_config(modelo: Any) -> set[str]:
    # lê campos do trainconfig quando o rfdetr expõe pydantic
    cfg_cls = getattr(modelo, "_train_config_class", None)
    fields = getattr(cfg_cls, "model_fields", None) if cfg_cls is not None else None
    return set(fields.keys()) if isinstance(fields, dict) else set()

def _chamar_train(modelo: Any, kwargs: dict[str, Any]) -> Any:
    # filtra parâmetros aceitos por train/trainconfig sem perder dataset_dir
    sig = inspect.signature(modelo.train)
    aceita_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    campos_cfg = _campos_train_config(modelo)

    if aceita_kwargs:
        validos = (
            {k: v for k, v in kwargs.items() if k in campos_cfg or k in sig.parameters}
            if campos_cfg
            else dict(kwargs)
        )
    else:
        permitidos = set(sig.parameters.keys()) | campos_cfg
        validos = {k: v for k, v in kwargs.items() if k in permitidos}

    if "dataset_dir" in kwargs and not validos.get("dataset_dir"):
        validos["dataset_dir"] = kwargs["dataset_dir"]
    return modelo.train(**validos)

def main() -> None:
    # executa fine-tuning piloto do rfdetr e salva manifesto alinhado
    parser = argparse.ArgumentParser(description="Fine-tuning piloto RF-DETR no WIDER Person")
    parser.add_argument("--dir-dataset", type=Path, default=DIR_DATASET)
    parser.add_argument("--dir-saida", type=Path, default=DIR_SAIDA)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-train", type=int, default=1500)
    parser.add_argument("--max-val", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    import rfdetr  # type: ignore

    random.seed(args.seed)
    os.environ.setdefault("PYTHONHASHSEED", str(args.seed))

    dir_dataset = args.dir_dataset.resolve()
    dir_saida = args.dir_saida.resolve()
    dir_saida.mkdir(parents=True, exist_ok=True)
    coco_train = preparar_coco_piloto(dir_dataset, dir_saida, "train", args.max_train, args.seed)
    coco_val = preparar_coco_piloto(dir_dataset, dir_saida, "val", args.max_val, args.seed)

    # monta raiz no formato roboflow/rfdetr (train e valid)
    dataset_dir_pilot = dir_saida / "dataset_pilot_view"
    splits_cfg = (
        ("train", "train", coco_train),
        ("val", "valid", coco_val),
    )
    for src_split, dst_split, json_src in splits_cfg:
        imgs_src = (dir_dataset / "images" / src_split).resolve()
        if not imgs_src.is_dir():
            raise FileNotFoundError(f"Pasta de imagens não encontrada: {imgs_src}")
        _montar_split_rfdetr(imgs_src, dataset_dir_pilot / dst_split, json_src)

    modelo_cls = getattr(rfdetr, "RFDETRBase", None) or getattr(rfdetr, "RFDETRMedium", None)
    if modelo_cls is None:
        raise RuntimeError("RFDETRBase/RFDETRMedium indisponível no pacote rfdetr")

    batch_efetivo = args.batch * args.grad_accum
    n_train = len(json.loads(coco_train.read_text(encoding="utf-8")).get("images", []))
    steps_estimados = int((n_train / max(1, batch_efetivo)) * args.epochs)

    t0 = time.perf_counter()
    modelo = modelo_cls()
    out_train = dir_saida / "train"
    out_train.mkdir(parents=True, exist_ok=True)

    _chamar_train(
        modelo,
        {
            "dataset_dir": str(dataset_dir_pilot),
            "epochs": args.epochs,
            "batch_size": args.batch,
            "grad_accum_steps": args.grad_accum,
            "lr": args.lr,
            "num_workers": args.num_workers,
            "output_dir": str(out_train),
            "device": args.device,
            "seed": args.seed,
        },
    )
    elapsed = round(time.perf_counter() - t0, 2)
    paridade_ok, motivo_paridade = _auditar_paridade_yolo(dir_saida, coco_train, coco_val)

    manifesto = {
        "etapa": "07.2_ft_rfdetr_pilot",
        "modelo": "rfdetr",
        "modo": "fine_tuning_pilot",
        "fine_tuning_aplicado": True,
        "status_execucao": "concluido",
        "device_solicitado": args.device,
        "dataset_dir_pilot": dataset_dir_pilot.as_posix(),
        "output_dir": out_train.as_posix(),
        "coco_train_pilot": coco_train.as_posix(),
        "coco_val_pilot": coco_val.as_posix(),
        "alinhamento": {
            "train_hash": _hash_coco(coco_train),
            "val_hash": _hash_coco(coco_val),
            "n_train_imagens": n_train,
            "batch_efetivo": batch_efetivo,
            "steps_estimados": steps_estimados,
            "paridade_amostral_yolo": paridade_ok,
            "motivo_paridade": motivo_paridade,
        },
        "parametros": {
            "epochs": args.epochs,
            "batch_size": args.batch,
            "grad_accum_steps": args.grad_accum,
            "lr": args.lr,
            "max_train": args.max_train,
            "max_val": args.max_val,
            "num_workers": args.num_workers,
            "seed": args.seed,
            "device": args.device,
        },
        "tempo_s": elapsed,
        "tempo_por_epoca_s": round(elapsed / args.epochs, 2) if args.epochs > 0 else None,
    }
    out_json = dir_saida / "manifesto_ft_rfdetr.json"
    out_json.write_text(json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"OK | rfdetr_ft | out={out_train} | manifesto={out_json.resolve()}")

if __name__ == "__main__":
    main()