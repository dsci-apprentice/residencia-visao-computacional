import os
import random
import importlib
import json
import shutil
from pathlib import Path
import platform
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import kagglehub

# configura a reprodutibilidade dos experimentos
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset_kaggle = "shashwat12a/wild-cats-dataset"
extensoes_validas = [".jpg", ".jpeg", ".png", ".bmp"]
qtd_amostras = 5

def inspecionar_dataset(caminho_base: Path):
    if not caminho_base.exists():
        raise FileNotFoundError(
            f"o caminho '{caminho_base}' não existe!"
        )

    print(f"\n=== diagnóstico do dataset: {caminho_base.resolve()} ===")

    total_geral = 0

    for classe in sorted(
        [d for d in caminho_base.iterdir() if d.is_dir()]
    ):
        imagens = [
            arquivo for arquivo in classe.iterdir()
            if arquivo.is_file()
            and arquivo.suffix.lower() in extensoes_validas
        ]

        if imagens:
            print(f"  - classe '{classe.name}': {len(imagens)} imagens")
            total_geral += len(imagens)

    print(f"\n=== total de imagens identificadas: {total_geral} ===")

def preparar_dataset_externo_local(caminho_cache: Path, caminho_destino: Path):
    mapa_normalizacao = {
        "Cheetah in wild": "cheetah",
        "Cougar in wild": "cougar",
        "Jaguar in wild": "jaguar",
        "Leopard in wild": "leopard",
        "Lion in wild": "lion",
        "Snow Leopard in wild": "snow_leopard",
        "Tiger in wild": "tiger"
    }

    # Se a pasta antiga 'resize-224' existir localmente, limpa para forçar a nova estrutura correta
    if caminho_destino.exists():
        subpastas_locais = [p.name for p in caminho_destino.iterdir() if p.is_dir()]
        if "resize-224" in subpastas_locais or not subpastas_locais:
            print("\nlimpando estrutura antiga/inadequada na pasta local...")
            shutil.rmtree(caminho_destino)

    caminho_destino.mkdir(parents=True, exist_ok=True)

    # Varre o cache do kaggle em busca de pastas que contenham imagens diretamente ou subpastas de classes
    pastas_candidatas = []
    for root, dirs, files in os.walk(caminho_cache):
        root_path = Path(root)
        # Se a pasta contiver subpastas que parecem classes de animais ou arquivos de imagem
        if any(d in root for d in ["wild", "wildcat", "dataset"]) or any(f.lower().endswith(tuple(extensoes_validas)) for f in files):
            pastas_candidatas.append(root_path)

    # Copia e padroniza encontrando as pastas de classes reais
    if not any(caminho_destino.iterdir()):
        print("\norganizando e padronizando o dataset externo na pasta local...")
        encontrou_classes = False
        
        for item in caminho_cache.glob("**/*"):
            if item.is_dir() and item.name in mapa_normalizacao:
                encontrou_classes = True
                nome_original = item.name
                nome_padronizado = mapa_normalizacao[nome_original]
                
                destino_sub = caminho_destino / nome_padronizado
                if not destino_sub.exists():
                    shutil.copytree(item, destino_sub)
                    print(f"  [ok] '{nome_original}' copiado para -> '{nome_padronizado}'")
        
        # Fallback genérico caso a busca exata não pegue
        if not encontrou_classes:
            for item in caminho_cache.iterdir():
                if item.is_dir() and item.name != "resize-224":
                    nome_original = item.name
                    nome_padronizado = nome_original.lower().replace(" ", "_")
                    destino_sub = caminho_destino / nome_padronizado
                    if not destino_sub.exists():
                        shutil.copytree(item, destino_sub)
                        print(f"  [ok] '{nome_original}' copiado para -> '{nome_padronizado}'")
    else:
        print("\n  [ok] dataset externo local já estruturado e pronto para uso.")

# aplica o mesmo pré-processamento utilizado no treinamento
transformacoes = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def executar_inferencia(modelo, dataset, indices, classes_modelo, origem):
    resultados = []

    with torch.inference_mode():
        for indice in indices:
            imagem, rotulo_real = dataset[indice]
            classe_real = dataset.classes[rotulo_real]

            entrada = imagem.unsqueeze(0).to(device)
            saidas = modelo(entrada)
            probabilidades = F.softmax(saidas, dim=1)
            confianca, predicao = torch.max(probabilidades, dim=1)

            indice_predito = predicao.item()
            classe_predita = classes_modelo[indice_predito]
            confianca_pct = confianca.item() * 100

            classes_compativeis = [
                classe.casefold() for classe in classes_modelo
            ]

            comparavel = classe_real.casefold() in classes_compativeis

            acertou = (
                classe_real.casefold() == classe_predita.casefold()
                if comparavel else None
            )

            resultado = {
                "origem": origem,
                "arquivo": str(dataset.samples[indice][0]),
                "classe_real": classe_real,
                "classe_predita": classe_predita,
                "confianca_percentual": round(confianca_pct, 2),
                "classes_compativeis": comparavel,
                "acertou": acertou,
                "tensor_original": imagem
            }

            resultados.append(resultado)

            print(
                f"  - real: {classe_real} | "
                f"predita: {classe_predita} | "
                f"confiança: {confianca_pct:.2f}%"
            )

    return resultados

def calcular_indicadores(resultados):
    confiancas = [
        resultado["confianca_percentual"]
        for resultado in resultados
    ]

    comparaveis = [
        resultado for resultado in resultados
        if resultado["acertou"] is not None
    ]

    acertos = sum(
        resultado["acertou"]
        for resultado in comparaveis
    )

    return {
        "total_imagens": len(resultados),
        "confianca_media_percentual": round(
            float(np.mean(confiancas)), 2
        ) if confiancas else 0,
        "total_classes_comparaveis": len(comparaveis),
        "acertos": int(acertos),
        "erros": len(comparaveis) - acertos,
        "acuracia_percentual": round(
            acertos / len(comparaveis) * 100, 2
        ) if comparaveis else None
    }

def gerar_visualizacao(resultados_desenvolvimento, resultados_externos, pasta_destino: Path):
    grupos = [
        ("Dataset de Desenvolvimento", resultados_desenvolvimento),
        ("Dataset Externo Padronizado", resultados_externos)
    ]

    fig, eixos = plt.subplots(
        2,
        qtd_amostras,
        figsize=(4 * qtd_amostras, 11)
    )

    media = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    desvio = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    for linha, (nome_grupo, resultados) in enumerate(grupos):
        for coluna in range(qtd_amostras):
            ax = eixos[linha, coluna]

            if coluna >= len(resultados):
                ax.axis("off")
                continue

            resultado = resultados[coluna]

            imagem = (
                resultado["tensor_original"] * desvio + media
            ).clamp(0, 1)

            imagem = imagem.permute(1, 2, 0).numpy()

            ax.imshow(imagem)
            ax.axis("off")

            confianca = resultado["confianca_percentual"]

            resultado_texto = ""
            if resultado["acertou"] is not None:
                resultado_texto = (
                    " (Correto)"
                    if resultado["acertou"]
                    else " (Erro)"
                )

            titulo = (
                f"Real: {resultado['classe_real']}\n"
                f"Pred: {resultado['classe_predita']}{resultado_texto}\n"
                f"Conf: {confianca:.1f}%"
            )

            cor_texto = "black"
            if resultado["acertou"] is True:
                cor_texto = "darkgreen"
            elif resultado["acertou"] is False:
                cor_texto = "firebrick"

            ax.set_title(
                titulo,
                fontsize=9,
                fontweight="bold",
                color=cor_texto,
                pad=6
            )

        eixos[linha, 0].set_ylabel(
            nome_grupo,
            fontsize=11,
            fontweight="bold",
            rotation=90,
            labelpad=15
        )

    plt.suptitle(
        "Análise Comparativa de Comportamento da CNN:\n"
        "Desenvolvimento vs. Mundo Real Padronizado",
        fontsize=14,
        fontweight="bold",
        y=0.96
    )

    plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.92])

    caminho_figura = (
        pasta_destino / "12_comparacao_comportamento_cnn.png"
    )

    plt.savefig(
        caminho_figura,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"  --> visualização gerada com sucesso em: {caminho_figura}")
    return caminho_figura

def executar_teste_externo_cnn():
    sistema_atual = platform.system().lower()
    pasta_outputs = Path(f"outputs/{sistema_atual}/01_cnn_scratch/runs/run_001")
    pasta_outputs.mkdir(parents=True, exist_ok=True)

    caminho_desenvolvimento = Path("dados_reorganizados/test")
    caminho_externo = Path("dataset_externo")
    caminho_pesos = pasta_outputs / "melhor_modelo.pt"

    print("\n=== TESTE EXTERNO DA CNN ===")
    print(f"ambiente operacional: {sistema_atual.upper()}")

    print("\ncarregando dataset de desenvolvimento...")
    if not caminho_desenvolvimento.exists():
        raise FileNotFoundError(
            f"o caminho do dataset de desenvolvimento "
            f"'{caminho_desenvolvimento}' não existe!"
        )

    inspecionar_dataset(caminho_desenvolvimento)

    dataset_desenvolvimento = datasets.ImageFolder(
        root=str(caminho_desenvolvimento),
        transform=transformacoes
    )

    classes_modelo = dataset_desenvolvimento.classes
    print(f"\nclasses de referência: {classes_modelo}")

    print("\nverificando/baixando dataset externo via kagglehub...")
    caminho_cache = Path(kagglehub.dataset_download(dataset_kaggle))
    preparar_dataset_externo_local(caminho_cache, caminho_externo)

    inspecionar_dataset(caminho_externo)

    dataset_externo = datasets.ImageFolder(
        root=str(caminho_externo),
        transform=transformacoes
    )

    print(f"\nclasses do dataset externo padronizado: {dataset_externo.classes}")

    print("\ncarregando modelo treinado...")
    if not caminho_pesos.exists():
        raise FileNotFoundError(
            f"o arquivo '{caminho_pesos}' não foi encontrado!"
        )

    modelo_module = importlib.import_module("05_modelo_cnn")
    CNNClassificadorGatos = modelo_module.CNNClassificadorGatos

    checkpoint = torch.load(
        caminho_pesos,
        map_location=device,
        weights_only=True
    )

    if "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    modelo = CNNClassificadorGatos(
        num_classes=len(classes_modelo)
    ).to(device)

    modelo.load_state_dict(checkpoint)
    modelo.eval()

    print(f"modelo carregado no dispositivo: {device}")

    print("\nselecionando imagens para inferência...")
    if len(dataset_desenvolvimento) == 0 or len(dataset_externo) == 0:
        raise ValueError(
            "um dos datasets não possui imagens disponíveis!"
        )

    qtd_dev = min(qtd_amostras, len(dataset_desenvolvimento))
    qtd_ext = min(qtd_amostras, len(dataset_externo))

    indices_dev = random.sample(
        range(len(dataset_desenvolvimento)),
        qtd_dev
    )

    indices_ext = random.sample(
        range(len(dataset_externo)),
        qtd_ext
    )

    print("\ninferindo imagens do dataset de desenvolvimento...")
    resultados_desenvolvimento = executar_inferencia(
        modelo,
        dataset_desenvolvimento,
        indices_dev,
        classes_modelo,
        "desenvolvimento"
    )

    print("\ninferindo imagens do dataset externo padronizado...")
    resultados_externos = executar_inferencia(
        modelo,
        dataset_externo,
        indices_ext,
        classes_modelo,
        "mundo_real_padronizado"
    )

    indicadores_desenvolvimento = calcular_indicadores(resultados_desenvolvimento)
    indicadores_externos = calcular_indicadores(resultados_externos)

    print("\n=== COMPARAÇÃO DOS RESULTADOS ===")
    print(
        f"confiança média no desenvolvimento: "
        f"{indicadores_desenvolvimento['confianca_media_percentual']}%"
    )
    print(
        f"confiança média no dataset externo: "
        f"{indicadores_externos['confianca_media_percentual']}%"
    )

    print("\ngerando visualização dos resultados...")
    caminho_figura = gerar_visualizacao(
        resultados_desenvolvimento,
        resultados_externos,
        pasta_outputs
    )

    def preparar_resultados(resultados):
        return [
            {
                chave: valor
                for chave, valor in resultado.items()
                if chave != "tensor_original"
            }
            for resultado in resultados
        ]

    relatorio = {
        "projeto": "Teste externo padronizado da CNN",
        "dataset_externo": dataset_kaggle,
        "seed": SEED,
        "dispositivo": str(device),
        "modelo": str(caminho_pesos),
        "resultados": {
            "desenvolvimento": {
                "indicadores": indicadores_desenvolvimento,
                "inferencias": preparar_resultados(resultados_desenvolvimento)
            },
            "mundo_real_padronizado": {
                "indicadores": indicadores_externos,
                "inferencias": preparar_resultados(resultados_externos)
            }
        }
    }

    caminho_json = (
        pasta_outputs / "12_relatorio_teste_externo_cnn.json"
    )

    with open(caminho_json, "w", encoding="utf-8") as arquivo:
        json.dump(
            relatorio,
            arquivo,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nvisualização salva em: {caminho_figura}")
    print(f"relatório json salvo em: {caminho_json}")
    print("\n=== TESTE EXTERNO CONCLUÍDO ===")

if __name__ == "__main__":
    executar_teste_externo_cnn()