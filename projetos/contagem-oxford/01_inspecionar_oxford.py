from __future__ import annotations

import json
from pathlib import Path
import kagglehub

try:
    import cv2
except ImportError:
    cv2 = None

DATASET_SLUG = "almightyj/oxford-town-centre"


def inspecionar_video(caminho_video: Path) -> None:
    print(f"\n--- VIDEO: {caminho_video.name} ---")
    if cv2 is None:
        print("  opencv-python não instalado; leitura de metadados ignorada.")
        return

    cap = cv2.VideoCapture(str(caminho_video))
    if not cap.isOpened():
        print("  Não foi possível abrir o vídeo com OpenCV.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    duracao_s = (total_frames / fps) if fps > 0 else 0.0
    print(f"  Resolução: {largura}x{altura}")
    print(f"  FPS: {fps:.3f}")
    print(f"  Frames: {total_frames} (~{duracao_s:.1f}s)")


def main() -> None:
    # baixa ou recupera o cache local do dataset via kagglehub
    raiz = Path(kagglehub.dataset_download(DATASET_SLUG))
    print(f"RAIZ: {raiz}")

    arquivos = sorted(p for p in raiz.rglob("*") if p.is_file())
    print(f"TOTAL_ARQUIVOS: {len(arquivos)}\n")

    for arq in arquivos[:60]:
        rel = arq.relative_to(raiz).as_posix()
        tamanho_mb = arq.stat().st_size / (1024 * 1024)
        print(f"  {rel}  ({tamanho_mb:.2f} MB)")

    # metadados do vídeo principal, se existir
    videos = [p for p in arquivos if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}]
    for vid in videos:
        inspecionar_video(vid)

    # amostra rápida de arquivos de anotação, calibração ou metadados
    extensoes_texto = {".csv", ".txt", ".json", ".xml", ".yaml", ".yml", ".ci", ".top"}
    amostras = [p for p in arquivos if p.suffix.lower() in extensoes_texto]
    for arq in amostras:
        print(f"\n--- AMOSTRA: {arq.relative_to(raiz).as_posix()} ---")
        if arq.suffix.lower() == ".json":
            try:
                dados = json.loads(arq.read_text(encoding="utf-8", errors="replace"))
                print(json.dumps(dados, indent=2, ensure_ascii=False)[:600])
                continue
            except Exception:
                pass
        linhas = arq.read_text(encoding="utf-8", errors="replace").splitlines()[:8]
        for ln in linhas:
            print(ln[:200])


if __name__ == "__main__":
    main()