import argparse
import json
import shutil
import sys
from pathlib import Path
import kagglehub
from PIL import Image

DATASET_HANDLE = "imneonizer/wider-person"
DIR_SAIDA_PADRAO = Path("outputs/wider_person_filtered")

# exclui regiões ignoradas e multidões sem instâncias individuais
ROTULOS_PERSON = {1, 2, 3}

def configurar_utf8_console() -> None:
    # garante saída UTF-8 mesmo quando executado fora do .ps1
    for stream in (sys.stdout, sys.stderr):
        reconfig = getattr(stream, "reconfigure", None)
        if callable(reconfig):
            try:
                reconfig(encoding="utf-8", errors="replace")
            except Exception:
                pass

def ler_ids_split(caminho_split: Path) -> list[str]:
    # lê os identificadores ignorando linhas em branco
    return [
        linha.strip()
        for linha in caminho_split.read_text(encoding="utf-8", errors="ignore").splitlines()
        if linha.strip()
    ]

def ler_caixas_split(
    caminho_txt: Path, largura: int, altura: int
) -> tuple[list[tuple[float, float, float, float]], int, int]:
    linhas = [
        l.strip()
        for l in caminho_txt.read_text(encoding="utf-8", errors="ignore").splitlines()
        if l.strip()
    ]
    if len(linhas) <= 1:
        return [], 0, 0

    caixas_xywh = []
    descartadas_ignore = 0
    descartadas_crowd = 0

    # ignora a primeira linha com a contagem de caixas
    for linha in linhas[1:]:
        partes = linha.split()
        if len(partes) < 5:
            continue

        try:
            classe_id = int(float(partes[0]))
            xmin, ymin, xmax, ymax = map(float, partes[1:5])
        except ValueError:
            continue

        if classe_id == 4:
            descartadas_ignore += 1
            continue
        if classe_id == 5:
            descartadas_crowd += 1
            continue
        if classe_id not in ROTULOS_PERSON:
            continue

        # limita as coordenadas às dimensões da imagem
        xmin = max(0.0, min(xmin, float(largura)))
        ymin = max(0.0, min(ymin, float(altura)))
        xmax = max(0.0, min(xmax, float(largura)))
        ymax = max(0.0, min(ymax, float(altura)))

        larg_box = xmax - xmin
        alt_box = ymax - ymin
        if larg_box <= 1.0 or alt_box <= 1.0:
            continue

        caixas_xywh.append((xmin, ymin, larg_box, alt_box))

    return caixas_xywh, descartadas_ignore, descartadas_crowd

def montar_rotulos_yolo(
    caixas_xywh: list[tuple[float, float, float, float]], largura: int, altura: int
) -> list[str]:
    # converte caixas em pixels para coordenadas normalizadas do yolo
    linhas_yolo = []
    for xmin, ymin, larg_box, alt_box in caixas_xywh:
        xc = (xmin + larg_box / 2.0) / largura
        yc = (ymin + alt_box / 2.0) / altura
        w = larg_box / largura
        h = alt_box / altura
        linhas_yolo.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return linhas_yolo


def construir_dataset(dir_dataset: Path, dir_saida: Path) -> None:
    resumo = {
        "dataset": DATASET_HANDLE,
        "rotulos_mapeados_person": sorted(ROTULOS_PERSON),
        "rotulos_excluidos": {4: "ignore_regions", 5: "crowd"},
        "classe_alvo": {0: "person"},
        "formatos_gerados": ["yolo_txt", "coco_json"],
        "splits": {},
    }

    id_anotacao = 1

    # processa apenas divisões com ground truth público
    for split_idx, split in enumerate(("train", "val"), start=1):
        ids = ler_ids_split(dir_dataset / f"{split}.txt")
        dir_imgs = dir_saida / "images" / split
        dir_labels = dir_saida / "labels" / split
        dir_coco = dir_saida / "coco" / split
        dir_imgs.mkdir(parents=True, exist_ok=True)
        dir_labels.mkdir(parents=True, exist_ok=True)
        dir_coco.mkdir(parents=True, exist_ok=True)

        coco_data = {
            "images": [],
            "annotations": [],
            "categories": [{"id": 0, "name": "person", "supercategory": "person"}],
        }

        total_imgs = 0
        total_caixas_person = 0
        total_ignore = 0
        total_crowd = 0
        imgs_sem_caixa = 0

        for img_seq, img_id in enumerate(ids, start=1):
            src_img = dir_dataset / "Images" / f"{img_id}.jpg"
            src_lbl = dir_dataset / "Annotations" / f"{img_id}.jpg.txt"
            if not src_img.exists() or not src_lbl.exists():
                continue

            with Image.open(src_img) as img:
                largura, altura = img.size

            caixas_xywh, n_ignore, n_crowd = ler_caixas_split(
                src_lbl, largura, altura
            )
            if not caixas_xywh:
                imgs_sem_caixa += 1

            # copia a imagem para uso compartilhado pelos modelos
            nome_img = f"{img_id}.jpg"
            shutil.copy2(src_img, dir_imgs / nome_img)

            # gera os rótulos normalizados no layout esperado pelo ultralytics
            linhas_yolo = montar_rotulos_yolo(caixas_xywh, largura, altura)
            (dir_labels / f"{img_id}.txt").write_text("\n".join(linhas_yolo), encoding="utf-8")

            # registra imagens e caixas no formato coco para o rf-detr
            id_imagem_coco = split_idx * 1_000_000 + img_seq
            coco_data["images"].append(
                {
                    "id": id_imagem_coco,
                    "file_name": nome_img,
                    "width": largura,
                    "height": altura,
                }
            )

            for xmin, ymin, larg_box, alt_box in caixas_xywh:
                coco_data["annotations"].append(
                    {
                        "id": id_anotacao,
                        "image_id": id_imagem_coco,
                        "category_id": 0,
                        "bbox": [
                            round(xmin, 2),
                            round(ymin, 2),
                            round(larg_box, 2),
                            round(alt_box, 2),
                        ],
                        "area": round(larg_box * alt_box, 2),
                        "iscrowd": 0,
                    }
                )
                id_anotacao += 1

            total_imgs += 1
            total_caixas_person += len(caixas_xywh)
            total_ignore += n_ignore
            total_crowd += n_crowd

            if total_imgs % 1000 == 0:
                print(f"[{split}] processadas {total_imgs}/{len(ids)} imagens...")

        # salva as anotações coco do split
        coco_path = dir_coco / "_annotations.coco.json"
        coco_path.write_text(json.dumps(coco_data), encoding="utf-8")

        resumo["splits"][split] = {
            "imagens": total_imgs,
            "caixas_person": total_caixas_person,
            "excluidas_ignore_4": total_ignore,
            "excluidas_crowd_5": total_crowd,
            "imagens_sem_caixa_valida": imgs_sem_caixa,
            "coco_json": str(coco_path.relative_to(dir_saida)),
        }
        print(
            f"[{split}] imgs={total_imgs} | person={total_caixas_person} | "
            f"ignore(4)={total_ignore} | crowd(5)={total_crowd} | sem_caixa={imgs_sem_caixa}"
        )

    # configura a classe única e os caminhos do dataset para o yolo
    yaml_dir = dir_saida / "yolo"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = yaml_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {dir_saida.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n  0: person\n",
        encoding="utf-8",
    )

    resumo_path = dir_saida / "dataset_resumo.json"
    resumo_path.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"--> artefatos salvos em: {dir_saida.resolve()}")

def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preparação do dataset WIDER Person (classe person)")
    parser.add_argument(
        "--dir-saida",
        type=Path,
        default=DIR_SAIDA_PADRAO,
        help="Diretório de saída do dataset filtrado",
    )
    parser.add_argument(
        "--pular-se-existe",
        action="store_true",
        help="Pula a reconstrução se dataset_resumo.json já existir no diretório de saída",
    )
    return parser

if __name__ == "__main__":
    configurar_utf8_console()
    args = criar_parser().parse_args()

    resumo_existente = args.dir_saida / "dataset_resumo.json"
    if args.pular_se_existe and resumo_existente.exists():
        print(f"--> dataset já preparado em: {args.dir_saida.resolve()} (pulando)")
        sys.exit(0)

    # recupera o dataset do cache e prepara a base canônica
    dir_cache = Path(kagglehub.dataset_download(DATASET_HANDLE))
    construir_dataset(dir_cache, args.dir_saida)