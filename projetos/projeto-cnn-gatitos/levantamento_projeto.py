import json
import os
from pathlib import Path

EXTENSOES_ESSENCIAIS = {
    ".py",
    ".ipynb",
    ".png",
    ".svg",
    ".csv",
    ".json",
    ".txt",
    ".log",
    ".md",
    ".html",
    ".pdf",
}
IGNORAR_PASTAS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "node_modules",
    ".ipynb_checkpoints",
}
IGNORAR_ARQUIVOS = {
    "inventario_workspace.json",
    "inventario_workspace_2.json",
}


def mapear_workspace(raiz=".", saida="inventario_essencial.json"):
    base = Path(raiz).resolve()
    arquivos = []
    graficos = []
    por_extensao = {}
    por_pasta = {}

    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORAR_PASTAS)
        for fname in sorted(filenames):
            if fname in IGNORAR_ARQUIVOS:
                continue

            fpath = Path(dirpath) / fname
            ext = fpath.suffix.lower()
            if ext not in EXTENSOES_ESSENCIAIS:
                continue

            rel = fpath.relative_to(base).as_posix()
            pasta = str(Path(rel).parent) if "/" in rel else "."
            tamanho_kb = round(fpath.stat().st_size / 1024, 2)

            arquivos.append({
                "caminho": rel,
                "kb": tamanho_kb,
            })
            por_extensao[ext] = por_extensao.get(ext, 0) + 1
            por_pasta[pasta] = por_pasta.get(pasta, 0) + 1

            if ext in {".png", ".svg"}:
                graficos.append(rel)

    resumo = {
        "raiz": base.name,
        "total_arquivos": len(arquivos),
        "por_extensao": dict(sorted(por_extensao.items())),
        "por_pasta": dict(sorted(por_pasta.items())),
        "graficos": graficos,
        "arquivos": arquivos,
    }

    destino = Path(saida)
    destino.write_text(
        json.dumps(resumo, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    print(
        f"Salvo em {destino.name} | Arquivos: {len(arquivos)} | Gráficos: {len(graficos)}"
    )
    print("Por extensão:", resumo["por_extensao"])
    if graficos:
        print("\n--- GRÁFICOS ---")
        for g in graficos:
            print(g)


if __name__ == "__main__":
    mapear_workspace(".")