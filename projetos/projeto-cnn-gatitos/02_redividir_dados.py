import random
import shutil
from pathlib import Path

import kagglehub

# identificador do dataset no Kaggle
DATASET = "gpiosenka/cats-in-the-wild-image-classification"

# destino dentro do projeto, independente da pasta de execução
PASTA_PROJETO_DADOS = Path(__file__).resolve().parent / "dados_reorganizados"

SEMENTE = 42
EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png"}
PROPORCAO_TREINO = 0.80
PROPORCAO_VALIDACAO = 0.10


def coletar_imagens_por_classe(origem: Path) -> dict[str, list[Path]]:
    # agrupa pela pasta-pai, ignorando maiúsculas na extensão
    imagens_por_classe: dict[str, list[Path]] = {}
    for caminho in origem.rglob("*"):
        if caminho.is_file() and caminho.suffix.lower() in EXTENSOES_IMAGEM:
            imagens_por_classe.setdefault(caminho.parent.name, []).append(caminho)

    # ordem fixa para o embaralhamento sempre partir da mesma lista
    for lista in imagens_por_classe.values():
        lista.sort(key=lambda p: p.as_posix())

    return imagens_por_classe


def dividir(lista: list[Path], rng: random.Random) -> tuple[list[Path], list[Path], list[Path]]:
    rng.shuffle(lista)
    total = len(lista)
    qtd_treino = int(total * PROPORCAO_TREINO)
    qtd_valid = int(total * PROPORCAO_VALIDACAO)

    treino = lista[:qtd_treino]
    valid = lista[qtd_treino:qtd_treino + qtd_valid]
    teste = lista[qtd_treino + qtd_valid:]
    return treino, valid, teste


def copiar(imagens: list[Path], pasta_destino: Path) -> None:
    # prefixo com a pasta de origem (train, valid, test) evita sobrescrita
    pasta_destino.mkdir(parents=True, exist_ok=True)
    for img in imagens:
        shutil.copy(img, pasta_destino / f"{img.parent.parent.name}_{img.name}")


def reorganizar_dataset(origem: Path, destino: Path, semente: int = SEMENTE) -> None:
    if not origem.is_dir():
        raise FileNotFoundError(f"pasta de origem não encontrada: {origem}")

    # coleta antes de apagar a divisão anterior
    print("coletando imagens por classe...")
    imagens_por_classe = coletar_imagens_por_classe(origem)

    # gerador próprio, independente do estado global do random
    rng = random.Random(semente)

    if destino.exists():
        print(f"removendo divisão anterior em: {destino.resolve()}")
        shutil.rmtree(destino)

    print("dividindo cada classe em 80% treino | 10% validação | 10% teste...")
    totais = {"train": 0, "valid": 0, "test": 0}

    for classe in sorted(imagens_por_classe):
        treino, valid, teste = dividir(imagens_por_classe[classe], rng)

        copiar(treino, destino / "train" / classe)
        copiar(valid, destino / "valid" / classe)
        copiar(teste, destino / "test" / classe)

        totais["train"] += len(treino)
        totais["valid"] += len(valid)
        totais["test"] += len(teste)

        total = len(treino) + len(valid) + len(teste)
        print(f"classe '{classe}': total {total} | treino: {len(treino)} | val: {len(valid)} | teste: {len(teste)}")

    total_geral = sum(totais.values())
    print(f"\ntotal de imagens copiadas: {total_geral}")
    print(f"redivisão concluída com sucesso em: {destino.resolve()}")


def main() -> None:
    caminho_cache = Path(kagglehub.dataset_download(DATASET))
    reorganizar_dataset(caminho_cache, PASTA_PROJETO_DADOS)


if __name__ == "__main__":
    main()