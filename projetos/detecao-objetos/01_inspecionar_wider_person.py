import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
import kagglehub
from PIL import Image, ImageDraw, ImageFont

DATASET_HANDLE = "imneonizer/wider-person"
DIR_SAIDA_PADRAO = Path("outputs/wider_person_filtered/inspecao")
GERAR_EXEMPLOS_PADRAO = True

CLASSES_WIDER = {
    1: ("pedestrians", "person (0)", (46, 204, 113)),
    2: ("riders", "person (0)", (52, 152, 219)),
    3: ("partially_visible", "person (0)", (241, 196, 15)),
    4: ("ignore", "excluida", (231, 76, 60)),
    5: ("crowd", "excluida", (155, 89, 182)),
}

def configurar_utf8_console() -> None:
    # garante saída/entrada UTF-8 mesmo quando executado fora do .ps1
    for stream in (sys.stdout, sys.stderr):
        reconfig = getattr(stream, "reconfigure", None)
        if callable(reconfig):
            try:
                reconfig(encoding="utf-8", errors="replace")
            except Exception:
                pass

def carregar_fonte(tamanho: int) -> ImageFont.ImageFont:
    # tenta fontes comuns do sistema antes de cair na fonte padrão do Pillow
    candidatos = [
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for caminho in candidatos:
        if caminho.exists():
            try:
                return ImageFont.truetype(str(caminho), tamanho)
            except OSError:
                continue
    return ImageFont.load_default()

def diagnosticar_dataset(dir_dataset: Path) -> None:
    # valida o diretório do dataset
    if not dir_dataset.exists():
        print(f"erro: o caminho '{dir_dataset}' não existe!")
        return

    extensoes_imagem = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    contador_ext = Counter()
    total_imagens = 0

    # contabiliza extensões e total de imagens
    for arquivo in dir_dataset.rglob("*"):
        if not arquivo.is_file():
            continue
        ext = arquivo.suffix.lower()
        contador_ext[ext] += 1
        if ext in extensoes_imagem:
            total_imagens += 1

    subpastas = ", ".join(sorted(p.name for p in dir_dataset.iterdir() if p.is_dir()))
    ext_resumo = ", ".join(f"{ext}: {qtd}" for ext, qtd in contador_ext.most_common(6))

    print("\n" + "=" * 62)
    print("WIDER PERSON — DIAGNÓSTICO RÁPIDO")
    print("=" * 62)
    print(f"pastas raiz : {subpastas}")
    print(f"imagens     : {total_imagens}")
    print(f"arquivos    : {ext_resumo}")

def ler_classes(dir_dataset: Path) -> dict[str, str]:
    # extrai as definições de classes do ReadMe.txt
    readme = dir_dataset / "ReadMe.txt"
    if not readme.exists():
        return {}

    texto = readme.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(r"class_label\s*=\s*(\d+)\s*:\s*([^\r\n']+)", texto)
    return {codigo.strip(): desc.strip() for codigo, desc in matches}

def mapear_splits_imagens(dir_dataset: Path) -> dict[str, str]:
    # mapeia cada image_id para train/val/test para rastreabilidade no JSON/mosaico
    mapa: dict[str, str] = {}
    for nome in ("train", "val", "test"):
        arq = dir_dataset / f"{nome}.txt"
        if not arq.exists():
            continue
        for linha in arq.read_text(encoding="utf-8", errors="ignore").splitlines():
            img_id = linha.strip()
            if img_id:
                mapa[img_id] = nome
    return mapa

def indexar_anotacoes(
    dir_dataset: Path, max_arquivos_classe: int = 9000
) -> tuple[Counter, list[tuple[str, str, list[str]]], dict[str, list[dict]]]:
    # contabiliza classes, guarda exemplos textuais e indexa caixas por imagem
    contador_classes = Counter()
    amostras_linhas = []
    caixas_por_imagem: dict[str, list[dict]] = {}
    annot_dir = dir_dataset / "Annotations"

    if not annot_dir.exists():
        return contador_classes, amostras_linhas, caixas_por_imagem

    for idx, arq in enumerate(sorted(annot_dir.glob("*.txt"))):
        if idx >= max_arquivos_classe:
            break
        linhas = [
            l.strip()
            for l in arq.read_text(encoding="utf-8", errors="ignore").splitlines()
            if l.strip()
        ]
        if len(linhas) <= 1:
            continue
        if len(amostras_linhas) < 2:
            amostras_linhas.append((arq.name, linhas[0], linhas[1:3]))

        nome_img = arq.name[:-4] if arq.name.lower().endswith(".txt") else arq.name
        caixas_img: list[dict] = []

        for linha in linhas[1:]:
            partes = linha.split()
            if len(partes) < 5:
                continue
            codigo = partes[0]
            contador_classes[codigo] += 1
            if codigo.isdigit():
                try:
                    bbox = [float(partes[1]), float(partes[2]), float(partes[3]), float(partes[4])]
                except ValueError:
                    continue
                caixas_img.append({"class_id": int(codigo), "bbox": bbox})

        if caixas_img:
            caixas_por_imagem[nome_img] = caixas_img

    return contador_classes, amostras_linhas, caixas_por_imagem


def resolver_imagem(dir_dataset: Path, nome_img: str) -> Path | None:
    # resolve o caminho da imagem independentemente da extensão ou subpasta
    candidatos = [
        dir_dataset / "Images" / nome_img,
        dir_dataset / "images" / nome_img,
        dir_dataset / nome_img,
    ]
    for cand in candidatos:
        if cand.exists():
            return cand

    stem = Path(nome_img).stem
    for pasta in (dir_dataset / "Images", dir_dataset / "images"):
        if pasta.exists():
            encontrados = list(pasta.rglob(f"{stem}.*"))
            if encontrados:
                return encontrados[0]
    return None

def gerar_mosaico(
    dir_dataset: Path,
    caixas_por_imagem: dict[str, list[dict]],
    dir_saida: Path,
    n_por_classe: int = 2,
    seed: int = 42,
    tamanho_celula: tuple[int, int] = (460, 300),
    dpi: int = 180,
) -> dict:
    # seleciona até n imagens distintas por classe bruta e monta grade horizontal (colunas = classes)
    rng = random.Random(seed)
    usadas: set[str] = set()
    mapa_splits = mapear_splits_imagens(dir_dataset)
    classes_ordenadas = sorted(CLASSES_WIDER.keys())

    por_classe: dict[int, list[dict]] = {k: [] for k in classes_ordenadas}
    faltantes: dict[int, int] = {}
    total_amostras = 0

    for cls_id in classes_ordenadas:
        candidatas = [
            img_name
            for img_name, boxes in caixas_por_imagem.items()
            if img_name not in usadas and any(b.get("class_id") == cls_id for b in boxes)
        ]
        rng.shuffle(candidatas)

        for img_name in candidatas:
            if len(por_classe[cls_id]) >= n_por_classe:
                break
            img_path = resolver_imagem(dir_dataset, img_name)
            if img_path is None:
                continue
            usadas.add(img_name)
            stem = Path(img_name).stem
            por_classe[cls_id].append(
                {
                    "image_id": img_name,
                    "split": mapa_splits.get(stem, "desconhecido"),
                    "path": img_path,
                    "boxes": caixas_por_imagem[img_name],
                }
            )
            total_amostras += 1

        faltantes[cls_id] = max(0, n_por_classe - len(por_classe[cls_id]))

    dir_saida.mkdir(parents=True, exist_ok=True)
    saida_png = dir_saida / "exemplos_classes.png"
    saida_json = dir_saida / "exemplos_classes.json"

    if total_amostras == 0:
        resumo = {
            "salvo": False,
            "motivo": "nenhuma imagem com anotação encontrada para montar o mosaico",
            "faltantes": faltantes,
        }
        saida_json.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
        return resumo

    cols = len(classes_ordenadas)
    rows = max(1, n_por_classe)
    cell_w, cell_h = tamanho_celula
    pad = 12
    banner_h = 56
    col_header_h = 40
    footer_h = 34

    canvas_w = pad + cols * (cell_w + pad)
    canvas_h = banner_h + col_header_h + rows * (cell_h + pad) + footer_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 22, 27))
    draw = ImageDraw.Draw(canvas)

    fonte_titulo = carregar_fonte(20)
    fonte_col = carregar_fonte(15)
    fonte_legenda = carregar_fonte(13)
    fonte_rodape = carregar_fonte(12)

    # banner superior com título e legenda única de cores
    draw.text(
        (pad, 14),
        "WIDER Person — Amostra por Classe Bruta (Curadoria)",
        fill=(240, 242, 246),
        font=fonte_titulo,
    )
    leg_x = canvas_w - pad
    for cls_id in reversed(classes_ordenadas):
        rotulo, destino, cor = CLASSES_WIDER[cls_id]
        texto_leg = f"{cls_id}:{rotulo} ({destino})"
        bbox_txt = draw.textbbox((0, 0), texto_leg, font=fonte_legenda)
        larg_txt = bbox_txt[2] - bbox_txt[0]
        box_w = 14
        leg_x -= larg_txt + box_w + 18
        draw.rectangle([leg_x, 19, leg_x + box_w, 19 + box_w], fill=cor)
        draw.text((leg_x + box_w + 5, 18), texto_leg, fill=(215, 220, 228), font=fonte_legenda)

    # cabeçalho fixo por coluna (evita repetir legenda em cada célula)
    y_col_hdr = banner_h
    for col_idx, cls_id in enumerate(classes_ordenadas):
        rotulo, destino, cor_classe = CLASSES_WIDER[cls_id]
        x_left = pad + col_idx * (cell_w + pad)
        draw.rectangle([x_left, y_col_hdr, x_left + cell_w, y_col_hdr + col_header_h], fill=(34, 38, 46))
        draw.rectangle([x_left, y_col_hdr, x_left + 6, y_col_hdr + col_header_h], fill=cor_classe)
        draw.text(
            (x_left + 16, y_col_hdr + 10),
            f"ID {cls_id} · {rotulo}  [{destino}]",
            fill=(242, 244, 248),
            font=fonte_col,
        )

    y_grid_top = banner_h + col_header_h + pad
    registros_json: list[dict] = []

    for row_idx in range(rows):
        y_top = y_grid_top + row_idx * (cell_h + pad)
        for col_idx, cls_id in enumerate(classes_ordenadas):
            x_left = pad + col_idx * (cell_w + pad)
            draw.rectangle([x_left, y_top, x_left + cell_w, y_top + cell_h], fill=(30, 33, 40))

            amostras_cls = por_classe[cls_id]
            if row_idx >= len(amostras_cls):
                draw.text(
                    (x_left + 16, y_top + cell_h // 2 - 8),
                    "sem amostra adicional",
                    fill=(150, 156, 168),
                    font=fonte_legenda,
                )
                continue

            item = amostras_cls[row_idx]
            img_path: Path = item["path"]
            boxes = item["boxes"]

            with Image.open(img_path) as im:
                im_rgb = im.convert("RGB")
                orig_w, orig_h = im_rgb.size
                escala = min(cell_w / orig_w, cell_h / orig_h)
                novo_w, novo_h = max(1, int(orig_w * escala)), max(1, int(orig_h * escala))
                redim = im_rgb.resize((novo_w, novo_h), Image.Resampling.LANCZOS)

                offset_x = x_left + (cell_w - novo_w) // 2
                offset_y = y_top + (cell_h - novo_h) // 2
                canvas.paste(redim, (offset_x, offset_y))

                # desenha as caixas gt com destaque para a classe da coluna
                for box in boxes:
                    b_cls = box.get("class_id")
                    _, _, cor_caixa = CLASSES_WIDER.get(b_cls, ("?", "?", (200, 200, 200)))
                    x1, y1, x2, y2 = box["bbox"]
                    rx1 = max(offset_x, offset_x + int(x1 * escala))
                    ry1 = max(offset_y, offset_y + int(y1 * escala))
                    rx2 = min(offset_x + novo_w, offset_x + int(x2 * escala))
                    ry2 = min(offset_y + novo_h, offset_y + int(y2 * escala))
                    if rx2 <= rx1 or ry2 <= ry1:
                        continue
                    largura = 3 if b_cls == cls_id else 1
                    draw.rectangle([rx1, ry1, rx2, ry2], outline=cor_caixa, width=largura)

            # selo discreto de split + id na célula
            selo = f"{item['split']} · {Path(item['image_id']).stem}"
            bbox_selo = draw.textbbox((0, 0), selo, font=fonte_rodape)
            selo_w = (bbox_selo[2] - bbox_selo[0]) + 14
            selo_h = (bbox_selo[3] - bbox_selo[1]) + 8
            sx1 = x_left + 8
            sy1 = y_top + cell_h - selo_h - 8
            draw.rectangle([sx1, sy1, sx1 + selo_w, sy1 + selo_h], fill=(18, 20, 24))
            draw.text((sx1 + 7, sy1 + 4), selo, fill=(225, 230, 238), font=fonte_rodape)

            registros_json.append(
                {
                    "class_id": cls_id,
                    "exemplo_idx": row_idx,
                    "split": item["split"],
                    "image_id": item["image_id"],
                    "n_boxes": len(boxes),
                }
            )

    rodape = (
        f"Orientação: horizontal (5×{rows}) | seed={seed} | "
        f"total={total_amostras} imagens | caixas espessas = classe da coluna"
    )
    draw.text((pad, canvas_h - footer_h + 9), rodape, fill=(165, 172, 184), font=fonte_rodape)

    canvas.save(saida_png, dpi=(dpi, dpi))

    resumo = {
        "salvo": True,
        "orientacao": "horizontal",
        "grade": f"{cols}x{rows}",
        "dpi": dpi,
        "arquivo": str(saida_png.resolve()),
        "n_por_classe": n_por_classe,
        "seed": seed,
        "total_imagens": total_amostras,
        "faltantes": faltantes,
        "amostras": registros_json,
    }
    saida_json.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumo

def auditar_splits(
    dir_dataset: Path,
    max_arquivos_classe: int = 9000,
    gerar_exemplos: bool = GERAR_EXEMPLOS_PADRAO,
    n_por_classe: int = 2,
    seed: int = 42,
    dpi_mosaico: int = 180,
    dir_saida: Path = DIR_SAIDA_PADRAO,
) -> None:
    print("\n--- splits (gabarito = métricas | sem gabarito = só visual) ---")
    print(f"{'split':<10} {'total':>7} {'c/ annot':>9} {'uso'}")
    print("-" * 62)

    totais_split = {}

    # verifica a disponibilidade de ground truth por divisão
    for nome in ("train", "val", "test"):
        arq = dir_dataset / f"{nome}.txt"
        if not arq.exists():
            continue
        ids = [
            l.strip()
            for l in arq.read_text(encoding="utf-8", errors="ignore").splitlines()
            if l.strip()
        ]
        com_annot = sum(
            1 for i in ids if (dir_dataset / "Annotations" / f"{i}.jpg.txt").exists()
        )
        uso = "treino/val (métricas)" if com_annot > 0 else "inferência cega (qualitativo)"
        totais_split[nome] = (len(ids), com_annot)
        print(f"{nome:<10} {len(ids):>7} {com_annot:>9}   {uso}")

    legenda = ler_classes(dir_dataset)
    contador_classes, amostras_linhas, caixas_por_imagem = indexar_anotacoes(
        dir_dataset, max_arquivos_classe=max_arquivos_classe
    )

    print("\n--- códigos encontrados nas anotações ---")
    if contador_classes:
        ordenados = sorted(
            contador_classes.items(),
            key=lambda x: int(x[0]) if x[0].isdigit() else 999,
        )
        for codigo, qtd in ordenados:
            desc = legenda.get(codigo, "não documentado no ReadMe")
            print(f"  id {codigo} ({desc}): {qtd} caixas")

    print("\n--- exemplo de caixa (n_linhas -> classe xmin ymin xmax ymax) ---")
    for nome_arq, qtd, caixas in amostras_linhas:
        print(f"  {nome_arq} (n={qtd}): {' ; '.join(caixas)}")

    if gerar_exemplos:
        resumo_mosaico = gerar_mosaico(
            dir_dataset=dir_dataset,
            caixas_por_imagem=caixas_por_imagem,
            dir_saida=dir_saida,
            n_por_classe=n_por_classe,
            seed=seed,
            dpi=dpi_mosaico,
        )
        print("\n--- exemplificação visual ---")
        if resumo_mosaico.get("salvo"):
            print(f"  mosaico salvo em : {resumo_mosaico['arquivo']}")
            print(
                f"  grade / dpi    : {resumo_mosaico['grade']} @ {resumo_mosaico['dpi']} dpi"
            )
            print(
                f"  imagens usadas : {resumo_mosaico['total_imagens']} "
                f"(faltantes: {resumo_mosaico['faltantes']})"
            )
        else:
            print(f"  não salvo        : {resumo_mosaico.get('motivo')}")

    # apresenta a conclusão sobre a disponibilidade e os critérios de anotação
    com_gt = sum(v[1] for v in totais_split.values())
    sem_gt = sum(v[0] - v[1] for v in totais_split.values())
    print("\nCONCLUSÃO:")
    print(
        f"  • {com_gt} imagens possuem ground truth público para avaliação quantitativa "
        f"(train/val); {sem_gt} permanecem sem anotação aberta (apoio qualitativo)."
    )
    print(
        "  • Critério para classe 'person': incluir IDs 1, 2 e 3 (pedestrians, riders, "
        "partially-visible) e excluir 4 (ignore regions) e 5 (crowd) para não penalizar "
        "regiões não-instanciadas ou não rotuladas de forma assimétrica."
    )
    print("=" * 62)

def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspeção do dataset WIDER Person")
    parser.add_argument("--max-arquivos", type=int, default=9000, help="Limite de arquivos em Annotations")
    parser.add_argument(
        "--gerar-exemplos",
        action="store_true",
        default=GERAR_EXEMPLOS_PADRAO,
        help="Gera mosaico visual de exemplos por classe (padrão: ativo)",
    )
    parser.add_argument(
        "--sem-exemplos",
        action="store_true",
        help="Desativa a geração do mosaico visual",
    )
    parser.add_argument("--n-por-classe", type=int, default=2, help="Quantidade de imagens por classe no mosaico")
    parser.add_argument("--seed", type=int, default=42, help="Seed para amostragem reproduzível")
    parser.add_argument("--dpi-mosaico", type=int, default=180, help="DPI do PNG gerado para o mosaico")
    parser.add_argument(
        "--dir-saida",
        type=Path,
        default=DIR_SAIDA_PADRAO,
        help="Diretório de saída para o mosaico e resumo",
    )
    return parser

if __name__ == "__main__":
    configurar_utf8_console()
    args = criar_parser().parse_args()
    gerar_exemplos = args.gerar_exemplos and not args.sem_exemplos
    # baixa o dataset ou recupera do cache
    dir_cache = Path(kagglehub.dataset_download(DATASET_HANDLE))
    diagnosticar_dataset(dir_cache)
    auditar_splits(
        dir_cache,
        max_arquivos_classe=args.max_arquivos,
        gerar_exemplos=gerar_exemplos,
        n_por_classe=args.n_por_classe,
        seed=args.seed,
        dpi_mosaico=args.dpi_mosaico,
        dir_saida=args.dir_saida,
    )