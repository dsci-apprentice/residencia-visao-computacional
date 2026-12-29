import json
import os
import platform
from pathlib import Path
import time
import torch

# ancora a pasta do projeto para saídas independentes do cwd
BASE_DIR = Path(__file__).resolve().parent

def coletar_metadados_hardware():
    # coleta informações do sistema e hardware
    metadados = {
        "sistema_operacional": platform.system(),
        "versao_so": platform.release(),
        "arquitetura": platform.machine(),
        "processador": platform.processor(),
        "cpus_disponiveis": os.cpu_count(),
        "versao_pytorch": torch.__version__,
        "cuda_disponivel": torch.cuda.is_available()
    }

    # verifica especificações da gpu se o cuda estiver ativo
    if torch.cuda.is_available():
        metadados["gpu_nome"] = torch.cuda.get_device_name(0)
        metadados["gpu_quantidade"] = torch.cuda.device_count()
        metadados["cuda_versao"] = torch.version.cuda

        # consulta a memória total da gpu em gigabytes
        memoria_total_bytes = torch.cuda.get_device_properties(0).total_memory
        metadados["gpu_memoria_total_gb"] = round(memoria_total_bytes / (1024 ** 3), 2)
    else:
        metadados["gpu_nome"] = "N/A (Execução em CPU)"

    return metadados

def salvar_relatorio_hardware(metadados):
    # detecção dinâmica do sistema operacional
    sistema_atual = platform.system().lower()
    pasta_outputs = BASE_DIR / "outputs" / sistema_atual / "01_cnn_scratch" / "runs" / "run_001"
    pasta_outputs.mkdir(parents=True, exist_ok=True)

    caminho_arquivo = pasta_outputs / "08_metadados_hardware.json"

    with open(caminho_arquivo, "w", encoding="utf-8") as f:
        json.dump(metadados, f, indent=4, ensure_ascii=False)

    print("=== metadados de hardware e ambiente coletados ===")
    for chave, valor in metadados.items():
        print(f"  - {chave}: {valor}")

    print(f"\n  --> relatório salvo com sucesso em: {caminho_arquivo}")

if __name__ == "__main__":
    inicio_tempo = time.time()

    dados_hardware = coletar_metadados_hardware()
    salvar_relatorio_hardware(dados_hardware)

    tempo_decorrido = time.time() - inicio_tempo
    print(f"tempo de execução do script de monitoramento: {tempo_decorrido:.4f} segundos")