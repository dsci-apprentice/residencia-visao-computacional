# Detecção de Pessoas (WIDER Person) — YOLO26 vs. RF-DETR

Pipeline automatizado de P&D para comparação entre **YOLO26** e **RF-DETR** na detecção da classe `person` no dataset **WIDER Person**, cobrindo desde a inspeção e preparação dos dados até o *baseline zero-shot*, auditoria qualitativa em HTML, piloto de *fine-tuning* e consolidação comparativa.

## Estrutura do Pipeline

| Etapa | Script | Descrição | Saída Principal |
| :--- | :--- | :--- | :--- |
| **01** | `01_inspecionar_wider_person.py` | Baixa/recupera o dataset via `kagglehub`, audita splits (`train`/`val`/`test`) e classes brutas | Diagnóstico no console e mosaico em `outputs/wider_person_filtered/inspecao/` |
| **02** | `02_preparar_dataset_person.py` | Mapeia classes `1`, `2` e `3` para `person (0)`, exclui `ignore (4)` e `crowd (5)` e gera anotações YOLO e COCO | `outputs/wider_person_filtered/` (`images/`, `labels/`, `coco/`, `yolo/data.yaml`) |
| **03** | `03_inferencia_e_comparacao.py` | Executa inferência *zero-shot* com YOLO26 e RF-DETR | `runs/baseline/predicoes_*.json` e `manifesto_inferencia.json` |
| **04** | `04_avaliar_metricas.py` | Calcula TP, FP, FN, Precision, Recall, F1 e AP no limiar IoU (splits com GT) | `runs/baseline/metricas_zero_shot_<split>.json` |
| **05** | `05_analise_qualitativa.py` | Auditoria complementar 1:1, priorização de casos críticos e geração do painel visual de erros | `runs/baseline/qualitativo/resumo_qualitativo_<split>.json` e `painel_erros_<split>.png` |
| **06** | `06_consolidar_relatorio_html.py` | Gera relatório HTML autocontido do baseline com gráficos SVG, tabela síntese, takeaways e conclusão | `runs/baseline/qualitativo/relatorio_analise_qualitativa_<split>.html` |
| **07.1** | `07.1_ft_yolo26_pilot.py` | *Fine-tuning* piloto do YOLO26 sem duplicar o dataset base; reconcilia pesos/CSV e salva `split_manifest.json` com hashes | `runs/ft_pilot_fair_3ep/yolo26/` (`weights/best.pt`, `weights/last.pt`, `results.csv`, `pilot_lists/split_manifest.json` e `manifesto_ft_yolo26.json`) |
| **07.2** | `07.2_ft_rfdetr_pilot.py` | *Fine-tuning* piloto do RF-DETR usando visão leve em COCO; audita paridade de *stems* com o YOLO26 | `runs/ft_pilot_fair_3ep/rfdetr/` (`train/` e `manifesto_ft_rfdetr.json`) |
| **08** | `08_consolidar_comparativo_pilot.py` | Consolida *baseline zero-shot* e piloto pareado de 3 épocas em JSON e relatório HTML autossuficiente (SVG, tabelas, hashes, conclusão e limitações) | `runs/comparativo_pilot_3ep/` (`comparativo_pilot_3ep.json` e `relatorio_comparativo_pilot_3ep.html`) |

## Como Executar

### Execução unificada (Windows / PowerShell)

O script `rodar_pipeline.ps1` cria o `.venv` (se não existir), instala `requirements.txt` (via verificação de hash), detecta CUDA/CPU automaticamente e orquestra as etapas `01` a `08`:

- Fluxo completo (pede confirmação antes de `07.1` / `07.2` e roda `08` se existir): `.\rodar_pipeline.ps1`
- Fluxo completo sem pausa interativa: `.\rodar_pipeline.ps1 -AutoConfirmarPiloto`
- Apenas consolidar o comparativo (`08`) a partir dos artefatos já salvos em `runs/`: `.\rodar_pipeline.ps1 -ApenasConsolidar`

## Notas de Reprodutibilidade

- **Rodada atual congelada (`runs/ft_pilot_fair_3ep/`):** os artefatos do piloto de 3 épocas (500 treino / 150 validação / `seed=42`) já estão reconciliados em disco e preservados para o relatório `08`.
- **Paridade amostral:** em novas execuções, rodar `07.1` antes de `07.2` na mesma pasta pai para que o RF-DETR valide automaticamente a identidade das amostras contra `pilot_lists/split_manifest.json`.