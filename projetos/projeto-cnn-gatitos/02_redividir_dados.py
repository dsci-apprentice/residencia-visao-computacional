import os
import shutil
from pathlib import Path
import random
import kagglehub

# carrega o dataset original
caminho_cache = Path(kagglehub.dataset_download("gpiosenka/cats-in-the-wild-image-classification"))

# define o diretório de destino
PASTA_PROJETO_DADOS = Path("./dados_reorganizados")

def fixar_sementes(seed=42):
    # garante reprodutibilidade
    random.seed(seed)


def reorganizar_dataset(origem: Path, destino: Path):
    fixar_sementes(42)

    # remove a divisão anterior
    if destino.exists():
        shutil.rmtree(destino)

    print("coletando imagens para divisão (80/10/10)...")

    # agrupa imagens por classe
    imagens_por_classe = {}
    for extensao in ['*.jpg', '*.jpeg', '*.png']:
        for img_path in origem.rglob(extensao):
            nome_classe = img_path.parent.name

            if nome_classe not in imagens_por_classe:
                imagens_por_classe[nome_classe] = []

            imagens_por_classe[nome_classe].append(img_path)

    for classe, lista_imgs in sorted(imagens_por_classe.items()):
        random.shuffle(lista_imgs)
        total = len(lista_imgs)

        # calcula as proporções de cada divisão
        qtd_train = int(total * 0.80)
        qtd_valid = int(total * 0.10)

        imgs_train = lista_imgs[:qtd_train]
        imgs_valid = lista_imgs[qtd_train:qtd_train + qtd_valid]
        imgs_test = lista_imgs[qtd_train + qtd_valid:]

        divisoes = {
            'train': imgs_train,
            'valid': imgs_valid,
            'test': imgs_test
        }

        # organiza e copia as imagens
        for div_nome, lista_div in divisoes.items():
            pasta_dest = destino / div_nome / classe
            pasta_dest.mkdir(parents=True, exist_ok=True)

            for img in lista_div:
                shutil.copy(img, pasta_dest / img.name)

        print(f"classe '{classe}': total {total} | treino: {len(imgs_train)} | val: {len(imgs_valid)} | teste: {len(imgs_test)}")

    print(f"\nredivisão concluída com sucesso em: {destino.resolve()}")

if __name__ == "__main__":
    reorganizar_dataset(caminho_cache, PASTA_PROJETO_DADOS)