import sys
from pathlib import Path
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

# definição dos caminhos das pastas reorganizadas
BASE_DIR = Path(__file__).resolve().parent
pasta_train = BASE_DIR / "dados_reorganizados" / "train"
pasta_valid = BASE_DIR / "dados_reorganizados" / "valid"
pasta_test = BASE_DIR / "dados_reorganizados" / "test"

# configuração padrão de resolução e tamanho do lote
img_size = (128, 128)
batch_size = 32

# definição dinâmica de workers conforme o sistema operacional
num_workers = 0 if sys.platform.startswith("win") else 2

# pipeline de transformação padrão para entrada do modelo
transform_base = transforms.Compose([
    transforms.Resize(img_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def _validar_pasta(caminho: Path) -> None:
    if not caminho.is_dir():
        raise FileNotFoundError(f"pasta não encontrada: {caminho}")

def obter_dataloaders(tamanho_lote: int = batch_size):
    _validar_pasta(pasta_train)
    _validar_pasta(pasta_valid)
    _validar_pasta(pasta_test)

    # criação dos datasets a partir da estrutura de pastas
    ds_train = datasets.ImageFolder(root=pasta_train, transform=transform_base)
    ds_valid = datasets.ImageFolder(root=pasta_valid, transform=transform_base)
    ds_test = datasets.ImageFolder(root=pasta_test, transform=transform_base)

    # configuração automática de workers e tamanho dinâmico do lote
    train_loader = DataLoader(ds_train, batch_size=tamanho_lote, shuffle=True, num_workers=num_workers)
    valid_loader = DataLoader(ds_valid, batch_size=tamanho_lote, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(ds_test, batch_size=tamanho_lote, shuffle=False, num_workers=num_workers)

    return train_loader, valid_loader, test_loader, ds_train.classes

if __name__ == "__main__":
    # teste de iteração no dataloader de treino
    train_loader, valid_loader, test_loader, classes = obter_dataloaders()
    imagens, rotulos = next(iter(train_loader))

    print(f"sistema operacional detectado: {sys.platform}")
    print(f"num_workers configurado automaticamente: {num_workers}")
    print(f"quantidade de classes encontradas: {len(classes)}")
    print(f"formato do lote de imagens (shape): {imagens.shape}")
    print(f"formato do lote de rótulos (shape): {rotulos.shape}")
    print(f"total de lotes no treino: {len(train_loader)}")