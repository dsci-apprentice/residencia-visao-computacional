import torch
import torch.nn as nn

class CNNClassificadorGatos(nn.Module):
    def __init__(self, num_classes=10):
        super(CNNClassificadorGatos, self).__init__()
        
        # bloco de extração de bordas e padrões simples
        self.bloco1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # bloco de extração de texturas e formas intermediárias
        self.bloco2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # bloco de extração de padrões complexos dos felinos
        self.bloco3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # adaptação espacial dinâmica para diferentes resoluções de entrada
        self.pool_adaptativo = nn.AdaptiveAvgPool2d((4, 4))
        
        # classificador denso final com dimensão de entrada fixa
        self.classificador = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.bloco1(x)
        x = self.bloco2(x)
        x = self.bloco3(x)
        x = self.pool_adaptativo(x)
        x = self.classificador(x)
        return x

if __name__ == "__main__":
    modelo = CNNClassificadorGatos(num_classes=10)
    
    # teste iterativo de passagem de tensores em diferentes resoluções
    for resolucao in [128, 224]:
        tensor_teste = torch.randn(32, 3, resolucao, resolucao)
        saida = modelo(tensor_teste)
        print(f"teste {resolucao}x{resolucao} -> entrada: {tensor_teste.shape} | saída (logits): {saida.shape}")