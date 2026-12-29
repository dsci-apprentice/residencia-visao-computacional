import math
import platform
from pathlib import Path
import kagglehub
import matplotlib.pyplot as plt
from PIL import Image

# ancora a pasta do projeto para saídas independentes do cwd
BASE_DIR = Path(__file__).resolve().parent

def gerar_caracterizacao_visual(caminho_base: Path):
    sistema_atual = platform.system().lower()
    pasta_saida = BASE_DIR / "outputs" / sistema_atual / "01_cnn_scratch" / "runs" / "run_001"
    pasta_saida.mkdir(parents=True, exist_ok=True)

    # prioriza train ou a primeira divisão com classes
    divisoes = [d for d in sorted(caminho_base.iterdir()) if d.is_dir()]
    divisao_alvo = next((d for d in divisoes if d.name.lower() == "train"), None)

    if divisao_alvo is None:
        divisao_alvo = next(
            (d for d in divisoes if any(c.is_dir() for c in d.iterdir())),
            None
        )

    if divisao_alvo is None:
        print("aviso: nenhuma divisão com classes encontrada para gerar 01_caracterizacao_visual_dataset.png.")
        return

    extensoes_validas = {".jpg", ".jpeg", ".png", ".bmp"}
    amostras = []

    # seleciona uma imagem por classe
    for classe in sorted([c for c in divisao_alvo.iterdir() if c.is_dir()]):
        imagens = sorted([
            f for f in classe.iterdir()
            if f.is_file() and f.suffix.lower() in extensoes_validas
        ])

        if imagens:
            amostras.append((classe.name, imagens[0]))

    if not amostras:
        print("aviso: nenhuma imagem encontrada para gerar 01_caracterizacao_visual_dataset.png.")
        return

    qtd = len(amostras)
    cols = min(5, qtd)
    rows = math.ceil(qtd / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 4.2 * rows))
    axes_list = [axes] if qtd == 1 else list(axes.flat)

    for idx, ax in enumerate(axes_list):
        if idx < qtd:
            nome_classe, img_path = amostras[idx]

            try:
                with Image.open(img_path) as img:
                    ax.imshow(img.convert("RGB"))
                ax.set_title(nome_classe, fontsize=10, fontweight="bold", pad=8)

            except Exception as exc:
                ax.text(
                    0.5, 0.5, f"Erro ao abrir\n{nome_classe}\n({exc})",
                    ha="center", va="center", fontsize=8
                )
                ax.set_title(nome_classe, fontsize=10, fontweight="bold", pad=8)

            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.axis("off")

    fig.suptitle(
        f"Caracterização Visual do Dataset ({divisao_alvo.name})",
        fontsize=12, fontweight="bold", y=0.97
    )
    fig.subplots_adjust(top=0.87, bottom=0.04, left=0.02, right=0.98, hspace=0.38, wspace=0.14)

    caminho_fig = pasta_saida / "01_caracterizacao_visual_dataset.png"
    plt.savefig(caminho_fig, dpi=200)
    plt.close(fig)
    print(f"--> caracterização visual salva em: {caminho_fig}")

def inspecionar_dataset(caminho_base: Path):
    # valida o diretório do dataset
    if not caminho_base.exists():
        print(f"erro: o caminho '{caminho_base}' não existe!")
        return

    print(f"\n=== diagnóstico do dataset bruto: {caminho_base.resolve()} ===\n")

    divisoes = [d for d in caminho_base.iterdir() if d.is_dir()]

    if not divisoes:
        print("nenhuma subpasta encontrada.")
        return

    extensoes_validas = {".jpg", ".jpeg", ".png", ".bmp"}
    total_geral_imagens = 0

    for divisao in sorted(divisoes):
        print(f"divisão: [{divisao.name.upper()}]")

        classes = [c for c in divisao.iterdir() if c.is_dir()]
        total_divisao = 0

        for classe in sorted(classes):
            # contabiliza as imagens de cada classe
            imagens = [
                f for f in classe.iterdir()
                if f.is_file() and f.suffix.lower() in extensoes_validas
            ]

            qtd = len(imagens)
            total_divisao += qtd

            print(f"  - classe '{classe.name}': {qtd} imagens")

        print(f"  --> total na divisão '{divisao.name}': {total_divisao} imagens\n")
        total_geral_imagens += total_divisao

    # apresenta o total de imagens do dataset
    print(f"=== total geral de imagens no dataset bruto: {total_geral_imagens} ===")

if __name__ == "__main__":
    # baixa o dataset ou recupera do cache
    print("verificando/baixando o dataset via kagglehub...")
    caminho_cache = Path(
        kagglehub.dataset_download(
            "gpiosenka/cats-in-the-wild-image-classification"
        )
    )

    inspecionar_dataset(caminho_cache)
    gerar_caracterizacao_visual(caminho_cache)