# Computer Vision Residency — Supporting Notes

Theoretical notes, leveling notebooks, experimental references, and consolidated computer vision deliverables from the Instituto Eldorado residency (Aug–Dec 2026).

- **GitHub Pages Reports:** https://dsci-apprentice.github.io/residencia-visao-computacional/
- **Feline Inference App (Streamlit):** https://felinos-mobilenet-ft.streamlit.app/

## Consolidated Projects

- **Feline Classification (`projeto-cnn-gatitos`):** `projetos/projeto-cnn-gatitos/` — 10 wild felid species; MobileNetV2 fine-tuning (`93.28%` validation accuracy), dynamic model comparison, and interactive Streamlit workbench (`index.html` portal included).
- **Person Detection (`deteccao-objetos`):** `projetos/deteccao-objetos/` — WIDER Person evaluation and pilot fine-tuning comparing YOLO26 and RF-DETR with consolidated dynamic HTML reporting.
- **Oxford Town Centre Tracking (`contagem-oxford`):** `projetos/contagem-oxford/` — CPU-tuned `RFDETRSmall` tracking and line-crossing pipeline (`TP=34`, `FP=8`, `FN=6`, `F1=0.829`, `MAE=7.35` frames), dynamic dashboard, and `preview_contagem.mp4`.

## Repository Layout

- `projetos/`: consolidated end-to-end pipelines (`projeto-cnn-gatitos`, `deteccao-objetos`, `contagem-oxford`).
- `estudos/nivelamento-visao-computacional/`: leveling notebooks and comparative analyses (`OpenCV` and `scikit-image`).
- `experimentos/visao-computacional-treino-pratico/`: exploratory image processing implementations.
- `.gitattributes`: repository-wide line-ending normalization (`LF` default, `CRLF` for `.ps1`, binary media).