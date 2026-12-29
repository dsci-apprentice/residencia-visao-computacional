# Person Detection (WIDER Person) — YOLO26 vs. RF-DETR

Automated R&D pipeline comparing **YOLO26** and **RF-DETR** for `person` class detection on the **WIDER Person** dataset, covering everything from data inspection and preparation to zero-shot baseline evaluation, HTML qualitative auditing, fine-tuning pilot, and comparative consolidation.

## Pipeline Structure

| Stage | Script | Description | Primary Output |
| :--- | :--- | :--- | :--- |
| **01** | `01_inspecionar_wider_person.py` | Downloads/retrieves the dataset via `kagglehub`, audits splits (`train`/`val`/`test`) and raw classes | Console diagnostics and mosaic in `outputs/wider_person_filtered/inspecao/` |
| **02** | `02_preparar_dataset_person.py` | Maps classes `1`, `2`, and `3` to `person (0)`, excludes `ignore (4)` and `crowd (5)`, and generates YOLO and COCO annotations | `outputs/wider_person_filtered/` (`images/`, `labels/`, `coco/`, `yolo/data.yaml`) |
| **03** | `03_inferencia_e_comparacao.py` | Runs zero-shot inference with YOLO26 and RF-DETR | `runs/baseline/predicoes_*.json` and `manifesto_inferencia.json` |
| **04** | `04_avaliar_metricas.py` | Computes TP, FP, FN, Precision, Recall, F1, and AP at the IoU threshold (splits with GT) | `runs/baseline/metricas_zero_shot_<split>.json` |
| **05** | `05_analise_qualitativa.py` | Complementary 1:1 audit, prioritization of critical cases, and visual error panel generation | `runs/baseline/qualitativo/resumo_qualitativo_<split>.json` and `painel_erros_<split>.png` |
| **06** | `06_consolidar_relatorio_html.py` | Generates a self-contained HTML baseline report with SVG charts, summary table, takeaways, and conclusion | `runs/baseline/qualitativo/relatorio_analise_qualitativa_<split>.html` |
| **07.1** | `07.1_ft_yolo26_pilot.py` | YOLO26 pilot fine-tuning without duplicating the base dataset; reconciles weights/CSV and saves `split_manifest.json` with hashes | `runs/ft_pilot_fair_3ep/yolo26/` (`weights/best.pt`, `weights/last.pt`, `results.csv`, `pilot_lists/split_manifest.json`, and `manifesto_ft_yolo26.json`) |
| **07.2** | `07.2_ft_rfdetr_pilot.py` | RF-DETR pilot fine-tuning using a lightweight COCO view; audits stem parity with YOLO26 | `runs/ft_pilot_fair_3ep/rfdetr/` (`train/` and `manifesto_ft_rfdetr.json`) |
| **08** | `08_consolidar_comparativo_pilot.py` | Consolidates zero-shot baseline and paired 3-epoch pilot into JSON and a self-contained HTML report (SVG, tables, hashes, conclusion, and limitations) | `runs/comparativo_pilot_3ep/` (`comparativo_pilot_3ep.json` and `relatorio_comparativo_pilot_3ep.html`) |

## How to Run

### Unified execution (Windows / PowerShell)

The `rodar_pipeline.ps1` script creates `.venv` (if it does not exist), installs `requirements.txt` (via hash verification), detects CUDA/CPU automatically, and orchestrates stages `01` through `08`:

- Full workflow (prompts for confirmation before `07.1` / `07.2` and runs `08` if present): `.\rodar_pipeline.ps1`
- Full workflow without interactive pause: `.\rodar_pipeline.ps1 -AutoConfirmarPiloto`
- Consolidate the comparison (`08`) only from artifacts already saved in `runs/`: `.\rodar_pipeline.ps1 -ApenasConsolidar`

## Reproducibility Notes

- **Current frozen run (`runs/ft_pilot_fair_3ep/`):** the 3-epoch pilot artifacts (500 train / 150 validation / `seed=42`) are already reconciled on disk and preserved for report `08`.
- **Sample parity:** on new runs, execute `07.1` before `07.2` in the same parent folder so RF-DETR automatically validates sample identity against `pilot_lists/split_manifest.json`.