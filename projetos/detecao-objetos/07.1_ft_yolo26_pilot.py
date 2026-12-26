from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

DIR_DATASET = Path("outputs/wider_person_filtered")
DIR_PESOS = Path("weights")
DIR_SAIDA = Path("runs/ft_pilot/yolo26")

def resolver_peso_base(dir_pesos: Path, peso: str) -> Path:
    # resolve caminho do checkpoint base em weights ou caminho explícito
    p = Path(peso)
    if p.is_absolute() or p.parent != Path("."):
        return p
    return dir_pesos / p.name

def _hash_arquivo(path: Path) -> str:
    # gera hash curto para rastrear a lista de amostras no manifesto
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]

def _carregar_stems_lista(txt_path: Path) -> list[str]:
    # extrai stems ordenados para auditoria de paridade amostral
    if not txt_path.is_file():
        return []
    linhas = [ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return sorted({Path(ln).stem for ln in linhas})

def preparar_data_yaml_piloto(
    dir_dataset: Path,
    dir_saida: Path,
    max_train: int | None,
    max_val: int | None,
    seed: int,
) -> tuple[Path, dict[str, Any]]:
    # cria sub-listas de treino/val para o piloto sem duplicar imagens
    import random
    rng = random.Random(seed)
    base_yaml = dir_dataset / "yolo" / "data.yaml"
    if not base_yaml.is_file():
        raise FileNotFoundError(f"data.yaml não encontrado: {base_yaml}")

    listas_dir = dir_saida / "pilot_lists"
    listas_dir.mkdir(parents=True, exist_ok=True)

    def _montar_lista(split: str, limite: int | None) -> Path:
        imgs = sorted((dir_dataset / "images" / split).glob("*.*"))
        if limite and limite > 0 and limite < len(imgs):
            imgs = sorted(rng.sample(imgs, limite))
        arq = listas_dir / f"{split}.txt"
        arq.write_text("\n".join(p.resolve().as_posix() for p in imgs) + "\n", encoding="utf-8")
        return arq

    tr_txt = _montar_lista("train", max_train)
    va_txt = _montar_lista("val", max_val)
    yaml_piloto = listas_dir / "data_pilot.yaml"
    yaml_piloto.write_text(
        f"path: {dir_dataset.resolve().as_posix()}\n"
        f"train: {tr_txt.resolve().as_posix()}\n"
        f"val: {va_txt.resolve().as_posix()}\n"
        "nc: 1\n"
        "names:\n  0: person\n",
        encoding="utf-8",
    )

    tr_stems = _carregar_stems_lista(tr_txt)
    va_stems = _carregar_stems_lista(va_txt)
    split_manifest = {
        "seed": seed,
        "train_count": len(tr_stems),
        "val_count": len(va_stems),
        "train_hash": _hash_arquivo(tr_txt),
        "val_hash": _hash_arquivo(va_txt),
        "train_stems": tr_stems,
        "val_stems": va_stems,
    }
    (listas_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return yaml_piloto, split_manifest

def _reconciliar_saida_yolo(dir_saida: Path, run_dir: Path) -> tuple[Path | None, Path | None, Path | None]:
    # garante best.pt, last.pt, results.csv e args.yaml na raiz de dir_saida
    weights_dst = dir_saida / "weights"
    weights_dst.mkdir(parents=True, exist_ok=True)

    best_dst: Path | None = None
    last_dst: Path | None = None
    for nome, eh_best in (("best.pt", True), ("last.pt", False)):
        src = run_dir / "weights" / nome
        if src.is_file():
            dst = weights_dst / nome
            shutil.copy2(src, dst)
            if eh_best:
                best_dst = dst
            else:
                last_dst = dst

    csv_dst: Path | None = None
    for extra in ("results.csv", "args.yaml"):
        src = run_dir / extra
        if src.is_file():
            dst = dir_saida / extra
            shutil.copy2(src, dst)
            if extra == "results.csv":
                csv_dst = dst

    return best_dst, last_dst, csv_dst

def main() -> None:
    # executa fine-tuning piloto do yolo26 e salva manifesto
    parser = argparse.ArgumentParser(description="Fine-tuning piloto YOLO26 no WIDER Person")
    parser.add_argument("--dir-dataset", type=Path, default=DIR_DATASET)
    parser.add_argument("--dir-pesos", type=Path, default=DIR_PESOS)
    parser.add_argument("--dir-saida", type=Path, default=DIR_SAIDA)
    parser.add_argument("--peso-base", default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--max-train", type=int, default=1500)
    parser.add_argument("--max-val", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    from ultralytics import YOLO

    dir_saida = args.dir_saida.resolve()
    dir_saida.mkdir(parents=True, exist_ok=True)
    peso_path = resolver_peso_base(args.dir_pesos, args.peso_base)
    yaml_piloto, split_manifest = preparar_data_yaml_piloto(
        args.dir_dataset, dir_saida, args.max_train, args.max_val, args.seed
    )

    t0 = time.perf_counter()
    modelo = YOLO(str(peso_path))
    kwargs: dict[str, Any] = {
        "data": str(yaml_piloto),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "lr0": args.lr0,
        "seed": args.seed,
        "project": str(dir_saida),
        "name": "train",
        "exist_ok": True,
        "verbose": False,
    }
    if args.device:
        kwargs["device"] = args.device

    res = modelo.train(**kwargs)
    elapsed = round(time.perf_counter() - t0, 2)

    save_dir = Path(getattr(res, "save_dir", dir_saida / "train")).resolve()
    best_pt, last_pt, results_csv = _reconciliar_saida_yolo(dir_saida, save_dir)

    manifesto = {
        "etapa": "07.1_ft_yolo26_pilot",
        "modelo": "yolo26",
        "modo": "fine_tuning_pilot",
        "fine_tuning_aplicado": True,
        "peso_base": peso_path.as_posix(),
        "best_weights": best_pt.as_posix() if best_pt else None,
        "last_weights": last_pt.as_posix() if last_pt else None,
        "results_csv": results_csv.as_posix() if results_csv else None,
        "save_dir_ultralytics": save_dir.as_posix(),
        "data_yaml": yaml_piloto.as_posix(),
        "alinhamento": {
            "train_hash": split_manifest["train_hash"],
            "val_hash": split_manifest["val_hash"],
            "n_train_imagens": split_manifest["train_count"],
            "n_val_imagens": split_manifest["val_count"],
            "split_manifest": (dir_saida / "pilot_lists" / "split_manifest.json").as_posix(),
        },
        "parametros": {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "lr0": args.lr0,
            "max_train": args.max_train,
            "max_val": args.max_val,
            "seed": args.seed,
        },
        "tempo_s": elapsed,
        "metrics_results_dict": getattr(res, "results_dict", {}) or {},
    }
    out_json = dir_saida / "manifesto_ft_yolo26.json"
    out_json.write_text(json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"OK | yolo26_ft | best={best_pt} | manifesto={out_json.resolve()}")

if __name__ == "__main__":
    main()