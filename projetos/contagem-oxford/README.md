# Oxford Town Centre Pedestrian Counting (`contagem-oxford`)

Pedestrian tracking and line-crossing counting pipeline on the **Oxford Town Centre** dataset (`almightyj/oxford-town-centre`, retrieved via `kagglehub`), using **RF-DETR** (`RFDETRSmall`) with CPU-friendly inference settings (`FRAME_STEP=2`, `INFER_SCALE=0.6`).

## Key Artifacts

- **Video preview:** `preview_contagem.mp4`
- **Evaluation dashboard:** `painel_avaliacao.html`
- **Environment:** Python virtual environment (`.venv`) and UTF-8 `requirements.txt`

## Reference Run (1,500 Frames)

- **Crossings:** 42 predicted vs. 40 ground-truth
- **Metrics:** `TP=34`, `FP=8`, `FN=6`, `F1=0.829`, `MAE=7.35` frames