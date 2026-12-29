from pathlib import Path
import platform
import random
from PIL import Image
import torch
import numpy as np
from torchvision import transforms
import matplotlib.pyplot as plt

# caminhos ancorados na pasta do projeto
BASE_DIR = Path(__file__).resolve().parent
pasta_train = BASE_DIR / "dados_reorganizados" / "train"
target_por_classe = 1000
img_size = (128, 128)

# define as transformações de augmentation
pipeline_augmentation = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomResizedCrop(size=img_size, scale=(0.85, 1.0)),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1))
])

def fixar_sementes(seed=42):
    # garante reprodutibilidade
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def demonstrar_transformacoes(pasta_treino: Path):
    classes = [c for c in pasta_treino.iterdir() if c.is_dir()]
    if not classes:
        return

    primeira_classe = sorted(classes)[0]
    # ignora imagens já aumentadas como base da demonstração
    imagens = sorted(
        f for f in primeira_classe.iterdir()
        if f.suffix.lower() in ['.jpg', '.jpeg', '.png'] and not f.name.startswith("aug_")
    )
    if not imagens:
        return

    caminho_img = imagens[0]
    with Image.open(caminho_img) as img:
        img_rgb = img.convert("RGB")

        # define transformações para demonstração
        t_flip = transforms.RandomHorizontalFlip(p=1.0)
        t_rot = transforms.RandomRotation(degrees=15)
        t_jitter = transforms.ColorJitter(brightness=0.5, contrast=0.5)
        t_crop = transforms.RandomResizedCrop(size=img_size, scale=(0.8, 0.8))
        t_affine = transforms.RandomAffine(degrees=0, translate=(0.15, 0.15))

        transformacoes_exemplo = {
            "Original": img_rgb,
            "Espelhamento (Flip)": t_flip(img_rgb),
            "Rotação (15°)": t_rot(img_rgb),
            "Color Jitter": t_jitter(img_rgb),
            "Recorte (Crop)": t_crop(img_rgb),
            "Translação (Affine)": t_affine(img_rgb)
        }

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for idx, (nome, img_transf) in enumerate(transformacoes_exemplo.items()):
            axes[idx].imshow(img_transf)
            axes[idx].set_title(nome, fontsize=11, fontweight="bold")
            axes[idx].axis("off")

        plt.suptitle("Demonstração Visual: Efeito das Transformações de Data Augmentation", fontsize=14, fontweight="bold")
        plt.tight_layout()

        # detecção dinâmica do sistema operacional
        sistema_atual = platform.system().lower()
        pasta_outputs = BASE_DIR / "outputs" / sistema_atual / "01_cnn_scratch" / "runs" / "run_001"
        pasta_outputs.mkdir(parents=True, exist_ok=True)

        caminho_salvar = pasta_outputs / "03_demonstracao_transformacoes.png"
        plt.savefig(caminho_salvar, dpi=300)
        plt.close()
        print(f"  --> painel de demonstração salvo em: {caminho_salvar}")

def gerar_data_augmentation(pasta_treino: Path, meta_por_classe: int):
    if not pasta_treino.exists():
        print(f"erro: pasta '{pasta_treino}' não encontrada. execute primeiro o script de divisão dos dados.")
        return

    print("=== iniciando data augmentation no conjunto de treino ===")

    classes = [c for c in pasta_treino.iterdir() if c.is_dir()]
    falhas = []

    for pasta_classe in sorted(classes):
        # usa apenas originais para evitar re-aumentar arquivos aug_*
        imagens_originais = sorted(
            f for f in pasta_classe.iterdir()
            if f.suffix.lower() in ['.jpg', '.jpeg', '.png'] and not f.name.startswith("aug_")
        )

        qtd_atual = len(imagens_originais)
        necessarias = meta_por_classe - qtd_atual

        if necessarias <= 0:
            print(f"classe '{pasta_classe.name}': meta atingida ({qtd_atual} imagens).")
            continue

        if qtd_atual == 0:
            print(f"classe '{pasta_classe.name}': nenhuma imagem encontrada.")
            continue

        print(f"gerando {necessarias} imagens para a classe '{pasta_classe.name}'...")

        contador_novas = 0
        idx_img_base = 0
        max_tentativas = necessarias * 5

        while contador_novas < necessarias and idx_img_base < max_tentativas:
            caminho_img_base = imagens_originais[idx_img_base % qtd_atual]

            try:
                with Image.open(caminho_img_base) as img:
                    img_rgb = img.convert("RGB")
                    img_aug = pipeline_augmentation(img_rgb)

                    # salva a imagem gerada
                    nome_nova = f"aug_{contador_novas:04d}_{caminho_img_base.name}"
                    caminho_salvar = pasta_classe / nome_nova
                    img_aug.save(caminho_salvar)

                    contador_novas += 1

            except Exception as e:
                falhas.append(f"{pasta_classe.name}/{caminho_img_base.name}: {e}")

            idx_img_base += 1

        print(f"  --> classe '{pasta_classe.name}': {len(list(pasta_classe.iterdir()))} imagens totais.")

    if falhas:
        print(f"\naviso: {len(falhas)} falha(s) no augmentation.")

    print("\n=== data augmentation concluído com sucesso! ===")

if __name__ == "__main__":
    fixar_sementes(42)

    gerar_data_augmentation(pasta_train, target_por_classe)
    demonstrar_transformacoes(pasta_train)