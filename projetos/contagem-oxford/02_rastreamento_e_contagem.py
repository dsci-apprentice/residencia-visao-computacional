from __future__ import annotations
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import cv2
import kagglehub
import numpy as np

DATASET_SLUG = "almightyj/oxford-town-centre"
PASTA_SAIDA = Path(__file__).resolve().parent / "saidas"

# controle de execução e otimizações para cpu
SO_FRAME_ZERO = False     # false roda o recorte com rastreamento e contagem
SALVAR_PREVIEW = True     # true gera preview_contagem.mp4 com caixas, id e linha
MAX_FRAMES = 1500         # cerca de 60s a 25 fps (0 = vídeo inteiro)
FRAME_STEP = 2            # processa 1 a cada 2 frames para cortar o tempo pela metade
INFER_SCALE = 0.6         # reduz resolução só na entrada do modelo e reescala as caixas
CONFIANCA_MIN = 0.45      # limiar mínimo do rf-detr para aceitar uma pessoa
LINHA_Y_REL = 0.58        # altura relativa da linha horizontal
MARGEM_Y = 12.0           # faixa de tolerância para evitar oscilação em cima da linha
IOU_MATCH_MIN = 0.15      # menor que 0.25 para compensar o salto do frame_step
MAX_FRAMES_SEM_MATCH = 4  # 4 passos equivalem a 8 frames originais com frame_step=2

@dataclass
class Deteccao:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float

@dataclass
class Trilha:
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    ultimo_frame: int
    perdidos: int = 0
    lado_anterior: int = 0  # -1 acima da linha, +1 abaixo, 0 dentro da margem
    contado: bool = False
    direcao_contagem: str = ""
    frame_contagem: int | None = None

def iou_box(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    # calcula a sobreposição (interseção / união) entre duas caixas
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    uniao = area_a + area_b - inter
    return inter / uniao if uniao > 0.0 else 0.0

def lado_linha(y: float, linha_y: float, margem: float) -> int:
    # classifica a base da caixa em relação à linha virtual
    if y < linha_y - margem:
        return -1
    if y > linha_y + margem:
        return 1
    return 0

class RastreadorSimples:
    def __init__(self, iou_min: float = IOU_MATCH_MIN, max_perdidos: int = MAX_FRAMES_SEM_MATCH) -> None:
        self.iou_min = iou_min
        self.max_perdidos = max_perdidos
        self._proximo_id = 1
        self.trilhas: list[Trilha] = []

    def atualizar(self, deteccoes: list[Deteccao], frame_idx: int) -> list[Trilha]:
        # associa detecções do frame atual às trilhas existentes por maior iou
        pares: list[tuple[float, int, int]] = []
        for t_idx, tr in enumerate(self.trilhas):
            box_t = (tr.x1, tr.y1, tr.x2, tr.y2)
            for d_idx, det in enumerate(deteccoes):
                box_d = (det.x1, det.y1, det.x2, det.y2)
                score_iou = iou_box(box_t, box_d)
                if score_iou >= self.iou_min:
                    pares.append((score_iou, t_idx, d_idx))

        pares.sort(key=lambda item: item[0], reverse=True)
        trilhas_casadas: set[int] = set()
        dets_casadas: set[int] = set()

        for _, t_idx, d_idx in pares:
            if t_idx in trilhas_casadas or d_idx in dets_casadas:
                continue
            det = deteccoes[d_idx]
            tr = self.trilhas[t_idx]
            tr.x1, tr.y1, tr.x2, tr.y2 = det.x1, det.y1, det.x2, det.y2
            tr.ultimo_frame = frame_idx
            tr.perdidos = 0
            trilhas_casadas.add(t_idx)
            dets_casadas.add(d_idx)

        # abre novo id para quem não casou com nenhuma trilha anterior
        for d_idx, det in enumerate(deteccoes):
            if d_idx in dets_casadas:
                continue
            self.trilhas.append(
                Trilha(
                    track_id=self._proximo_id,
                    x1=det.x1,
                    y1=det.y1,
                    x2=det.x2,
                    y2=det.y2,
                    ultimo_frame=frame_idx,
                )
            )
            self._proximo_id += 1

        # mantém trilhas ausentes por até max_perdidos passos
        ativas: list[Trilha] = []
        for t_idx, tr in enumerate(self.trilhas):
            if t_idx not in trilhas_casadas:
                tr.perdidos += 1
            if tr.perdidos <= self.max_perdidos:
                ativas.append(tr)
        self.trilhas = ativas
        return self.trilhas

def carregar_modelo_rfdetr() -> tuple[Any, str]:
    # prioriza rfdetrsmall para reduzir custo na cpu; cai para rfdetrbase se indisponível
    try:
        from rfdetr import RFDETRSmall  # type: ignore
        modelo = RFDETRSmall()
        nome = "RFDETRSmall"
    except Exception:
        from rfdetr import RFDETRBase  # type: ignore
        modelo = RFDETRBase()
        nome = "RFDETRBase"

    if hasattr(modelo, "optimize_for_inference"):
        try:
            modelo.optimize_for_inference()
        except Exception:
            pass
    return modelo, nome

def prever_pessoas_rfdetr(modelo: Any, frame_bgr: np.ndarray, limiar: float, escala: float = INFER_SCALE) -> list[Deteccao]:
    if 0.0 < escala < 1.0:
        frame_entrada = cv2.resize(frame_bgr, (0, 0), fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
        fator_inv = 1.0 / escala
    else:
        frame_entrada = frame_bgr
        fator_inv = 1.0

    frame_rgb = cv2.cvtColor(frame_entrada, cv2.COLOR_BGR2RGB)
    resultado = modelo.predict(frame_rgb, threshold=limiar)

    xyxy = getattr(resultado, "xyxy", None)
    conf = getattr(resultado, "confidence", None)
    class_id = getattr(resultado, "class_id", None)

    if xyxy is None and isinstance(resultado, (list, tuple)) and len(resultado) > 0:
        det = resultado[0]
        xyxy = getattr(det, "xyxy", None)
        conf = getattr(det, "confidence", None)
        class_id = getattr(det, "class_id", None)

    if xyxy is None:
        return []

    caixas = np.asarray(xyxy, dtype=float)
    scores = np.asarray(conf, dtype=float) if conf is not None else np.ones(len(caixas), dtype=float)
    classes = np.asarray(class_id) if class_id is not None else None

    deteccoes: list[Deteccao] = []
    for i, box in enumerate(caixas):
        score = float(scores[i]) if i < len(scores) else 1.0
        if score < limiar:
            continue
        # no rf-detr com pesos coco, pessoa usa class_id 1
        if classes is not None and i < len(classes):
            cid = classes[i]
            if cid is not None and str(cid) not in {"1", "person"}:
                continue
        x1, y1, x2, y2 = [float(v) * fator_inv for v in box[:4]]
        deteccoes.append(Deteccao(x1=x1, y1=y1, x2=x2, y2=y2, score=score))
    return deteccoes

def calcular_contagem_gt(caminho_top: Path, linha_y: float, margem: float, max_frames: int) -> dict[str, Any]:
    # aplica a mesma regra de cruzamento da linha sobre o gabarito .top
    trajetorias: dict[int, list[tuple[int, float]]] = {}
    with caminho_top.open("r", encoding="utf-8", errors="replace", newline="") as f:
        for linha in csv.reader(f):
            if len(linha) < 12:
                continue
            try:
                person_id = int(float(linha[0]))
                frame_idx = int(float(linha[1]))
                y2_corpo = float(linha[11])
            except ValueError:
                continue
            if max_frames > 0 and frame_idx >= max_frames:
                continue
            trajetorias.setdefault(person_id, []).append((frame_idx, y2_corpo))

    eventos: list[dict[str, Any]] = []
    descendo = 0
    subindo = 0

    for person_id, pontos in trajetorias.items():
        pontos.sort(key=lambda item: item[0])
        lado_prev = 0
        for frame_idx, y_val in pontos:
            if math.isnan(y_val):
                continue
            lado_atual = lado_linha(y_val, linha_y, margem)
            if lado_atual == 0:
                continue
            if lado_prev != 0 and lado_atual != lado_prev:
                direcao = "descendo" if lado_atual > lado_prev else "subindo"
                if direcao == "descendo":
                    descendo += 1
                else:
                    subindo += 1
                eventos.append(
                    {
                        "id": person_id,
                        "frame": frame_idx,
                        "direcao": direcao,
                        "y_base": round(y_val, 2),
                    }
                )
                break
            lado_prev = lado_atual

    return {
        "total_cruzamentos": len(eventos),
        "descendo": descendo,
        "subindo": subindo,
        "eventos": eventos,
    }

def executar_teste_frame_zero(cap: cv2.VideoCapture, modelo: Any, linha_y: float, largura: int) -> None:
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("não foi possível ler o frame 0 do vídeo")

    deteccoes = prever_pessoas_rfdetr(modelo, frame, CONFIANCA_MIN, INFER_SCALE)
    cv2.line(frame, (0, int(linha_y)), (largura, int(linha_y)), (0, 0, 255), 3)

    for det in deteccoes:
        cv2.rectangle(frame, (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2)), (255, 180, 0), 2)
        cv2.putText(
            frame,
            f"{det.score:.2f}",
            (int(det.x1), max(20, int(det.y1) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 180, 0),
            2,
        )

    caminho_img = PASTA_SAIDA / "frame0_teste.png"
    cv2.imwrite(str(caminho_img), frame)
    scores_str = ", ".join(f"{d.score:.2f}" for d in deteccoes[:10])
    print(f"FRAME 0: {len(deteccoes)} detecções | scores: [{scores_str}] | salvo em {caminho_img}")

def main() -> None:
    raiz = Path(kagglehub.dataset_download(DATASET_SLUG))
    caminho_video = raiz / "TownCentreXVID.mp4"
    caminho_gt = raiz / "TownCentre-groundtruth.top"

    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(caminho_video))
    if not cap.isOpened():
        raise RuntimeError(f"falha ao abrir vídeo: {caminho_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    linha_y = altura * LINHA_Y_REL

    modelo, nome_modelo = carregar_modelo_rfdetr()

    if SO_FRAME_ZERO:
        executar_teste_frame_zero(cap, modelo, linha_y, largura)
        return

    limite_frames = total_frames_video if MAX_FRAMES <= 0 else min(total_frames_video, MAX_FRAMES)
    caminho_preview = PASTA_SAIDA / "preview_contagem.mp4"
    writer = None
    if SALVAR_PREVIEW:
        writer = cv2.VideoWriter(
            str(caminho_preview),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps / max(1, FRAME_STEP),
            (largura, altura),
        )

    rastreador = RastreadorSimples()
    eventos_pred: list[dict[str, Any]] = []
    cont_descendo = 0
    cont_subindo = 0
    total_deteccoes = 0
    frames_inferidos = 0

    t_inicio = time.perf_counter()
    frame_idx = 0

    while frame_idx < limite_frames:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % max(1, FRAME_STEP) != 0:
            frame_idx += 1
            continue

        deteccoes = prever_pessoas_rfdetr(modelo, frame, CONFIANCA_MIN, INFER_SCALE)
        total_deteccoes += len(deteccoes)
        frames_inferidos += 1
        trilhas = rastreador.atualizar(deteccoes, frame_idx)

        for tr in trilhas:
            y_ancora = tr.y2
            lado_atual = lado_linha(y_ancora, linha_y, MARGEM_Y)
            if not tr.contado and lado_atual != 0:
                if tr.lado_anterior != 0 and lado_atual != tr.lado_anterior:
                    direcao = "descendo" if lado_atual > tr.lado_anterior else "subindo"
                    tr.contado = True
                    tr.direcao_contagem = direcao
                    tr.frame_contagem = frame_idx
                    if direcao == "descendo":
                        cont_descendo += 1
                    else:
                        cont_subindo += 1
                    eventos_pred.append(
                        {
                            "track_id": tr.track_id,
                            "frame": frame_idx,
                            "direcao": direcao,
                            "x": round(0.5 * (tr.x1 + tr.x2), 1),
                            "y_base": round(y_ancora, 1),
                        }
                    )
                tr.lado_anterior = lado_atual

            if writer is not None:
                cor = (0, 220, 0) if tr.contado else (255, 180, 0)
                cv2.rectangle(frame, (int(tr.x1), int(tr.y1)), (int(tr.x2), int(tr.y2)), cor, 2)
                cv2.putText(
                    frame,
                    f"ID {tr.track_id}",
                    (int(tr.x1), max(20, int(tr.y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    cor,
                    2,
                )

        if writer is not None:
            cv2.line(frame, (0, int(linha_y)), (largura, int(linha_y)), (0, 0, 255), 3)
            total_pred = cont_descendo + cont_subindo
            cv2.putText(
                frame,
                f"Frame {frame_idx}/{limite_frames} | Total: {total_pred} (D:{cont_descendo} S:{cont_subindo})",
                (24, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
            )
            writer.write(frame)

        if frames_inferidos % 50 == 0:
            print(f"progresso: frame {frame_idx}/{limite_frames} ({frames_inferidos} inferidos) | total: {cont_descendo + cont_subindo}")

        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    tempo_s = time.perf_counter() - t_inicio
    fps_efetivo = (frames_inferidos / tempo_s) if tempo_s > 0 else 0.0
    gt_resumo = calcular_contagem_gt(caminho_gt, linha_y, MARGEM_Y, limite_frames)

    caminho_csv_pred = PASTA_SAIDA / "contagem_pred.csv"
    with caminho_csv_pred.open("w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=["track_id", "frame", "direcao", "x", "y_base"])
        escritor.writeheader()
        escritor.writerows(eventos_pred)

    caminho_csv_gt = PASTA_SAIDA / "contagem_gt.csv"
    with caminho_csv_gt.open("w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=["id", "frame", "direcao", "y_base"])
        escritor.writeheader()
        escritor.writerows(gt_resumo["eventos"])

    resumo = {
        "modelo": nome_modelo,
        "dataset": DATASET_SLUG,
        "frames_lidos": frame_idx,
        "frames_inferidos": frames_inferidos,
        "frame_step": FRAME_STEP,
        "infer_scale": INFER_SCALE,
        "fps_video": round(fps, 3),
        "resolucao": f"{largura}x{altura}",
        "linha_y_px": round(linha_y, 1),
        "margem_y_px": MARGEM_Y,
        "confianca_min": CONFIANCA_MIN,
        "tempo_execucao_s": round(tempo_s, 2),
        "fps_efetivo_inferencia": round(fps_efetivo, 2),
        "total_deteccoes_brutas": total_deteccoes,
        "predicao": {
            "total": cont_descendo + cont_subindo,
            "descendo": cont_descendo,
            "subindo": cont_subindo,
        },
        "ground_truth": {
            "total": gt_resumo["total_cruzamentos"],
            "descendo": gt_resumo["descendo"],
            "subindo": gt_resumo["subindo"],
        },
        "arquivos": {
            "preview_mp4": str(caminho_preview) if SALVAR_PREVIEW else None,
            "contagem_pred_csv": str(caminho_csv_pred),
            "contagem_gt_csv": str(caminho_csv_gt),
        },
    }

    caminho_json = PASTA_SAIDA / "resumo_execucao.json"
    caminho_json.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumo, indent=2, ensure_ascii=False))

    # tabela curta no terminal para leitura rápida após o json
    p_tot, g_tot = resumo["predicao"]["total"], resumo["ground_truth"]["total"]
    p_d, g_d = resumo["predicao"]["descendo"], resumo["ground_truth"]["descendo"]
    p_s, g_s = resumo["predicao"]["subindo"], resumo["ground_truth"]["subindo"]
    print("\nSENTIDO   | PRED | GT  | DIFF")
    print(f"descendo  | {p_d:4d} | {g_d:3d} | {p_d - g_d:+4d}")
    print(f"subindo   | {p_s:4d} | {g_s:3d} | {p_s - g_s:+4d}")
    print(f"total     | {p_tot:4d} | {g_tot:3d} | {p_tot - g_tot:+4d}")

if __name__ == "__main__":
    main()