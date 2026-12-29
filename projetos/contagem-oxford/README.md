# Oxford Town Centre Pedestrian Counting (`contagem-oxford`)

Pedestrian tracking and line-crossing counting pipeline on the **Oxford Town Centre** dataset (`almightyj/oxford-town-centre`, retrieved via `kagglehub`), using **RF-DETR** (`RFDETRSmall`) with CPU-friendly inference settings (`FRAME_STEP=2`, `INFER_SCALE=0.6`).

## Key Artifacts

- **Video preview:** `saidas/preview_contagem.mp4`
- **Evaluation dashboard:** `saidas/painel_avaliacao.html` (dynamic JSON loading via `fetch` with upload/`localStorage`/embedded fallback)
- **Environment:** Python virtual environment (`.venv`) and UTF-8 `requirements.txt`

## Reference Run (1,500 Frames)

- **Crossings:** 42 predicted vs. 40 ground-truth
- **Metrics:** `TP=34`, `FP=8`, `FN=6`, `F1=0.829`, `MAE=7.35` frames