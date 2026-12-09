import json
from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms

st.set_page_config(
    page_title="P&D — Inferência MobileNetV2 (Fine-Tuning)",
    layout="wide",
)

GITHUB_PAGES_URL = "https://dsci-apprentice.github.io/projeto-cnn-gatitos/"

CHECKPOINTS_PADRAO = [
    Path("outputs/windows/03_fine_tuning/runs/run_001/mobilenet_fine_tuning.pth"),
    Path("outputs/linux/03_fine_tuning/runs/run_001/mobilenet_fine_tuning.pth"),
]

CLASSES_PADRAO = [
    "AFRICAN LEOPARD",
    "CARACAL",
    "CHEETAH",
    "CLOUDED LEOPARD",
    "JAGUAR",
    "LIONS",
    "OCELOT",
    "PUMA",
    "SNOW LEOPARD",
    "TIGER",
]

PASTAS_CLASSES_CANDIDATAS = [
    Path("dados_reorganizados/train"),
    Path.home()
    / ".cache/kagglehub/datasets/gpiosenka/cats-in-the-wild-image-classification/versions/1/train",
]


def descobrir_classes_em_pasta(caminho_pasta: str) -> list[str] | None:
    if not caminho_pasta.strip():
        return None
    pasta = Path(caminho_pasta.strip())
    if not pasta.exists() or not pasta.is_dir():
        return None
    subpastas = sorted([item.name for item in pasta.iterdir() if item.is_dir()])
    return subpastas if subpastas else None


def pasta_padrao_existente() -> str:
    for candidata in PASTAS_CLASSES_CANDIDATAS:
        if candidata.exists() and candidata.is_dir():
            return str(candidata)
    return str(PASTAS_CLASSES_CANDIDATAS[0])


def carregar_metricas_referencia(caminho_checkpoint: str) -> dict | None:
    ckpt_path = Path(caminho_checkpoint)
    relatorio_json = ckpt_path.parent / "10_relatorio_fine_tuning.json"
    if not relatorio_json.exists():
        return None
    try:
        return json.loads(relatorio_json.read_text(encoding="utf-8"))
    except Exception:
        return None


def extrair_acuracia_referencia(dados_json: dict | None) -> str | None:
    if not isinstance(dados_json, dict):
        return None
    for chave in ("acuracia_teste", "test_accuracy", "acuracia_validacao", "val_accuracy", "acuracia"):
        valor = dados_json.get(chave)
        if isinstance(valor, (int, float)):
            pct = valor * 100 if valor <= 1.0 else valor
            return f"{pct:.2f}%"
    return None


@st.cache_resource
def carregar_modelo(caminho_checkpoint: str, num_classes: int):
    device = torch.device("cpu")
    modelo = models.mobilenet_v2(weights=None)
    in_features = modelo.classifier[1].in_features
    modelo.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    estado = torch.load(caminho_checkpoint, map_location=device)
    if isinstance(estado, dict) and "model_state_dict" in estado:
        estado = estado["model_state_dict"]
    modelo.load_state_dict(estado)
    modelo.to(device)
    modelo.eval()
    return modelo, device


def obter_transformacao():
    return transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def prever_imagem(imagem: Image.Image, modelo, device, classes: list[str]):
    transform = obter_transformacao()
    tensor = transform(imagem.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = modelo(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    ordem = np.argsort(probs)[::-1]
    return [(classes[i], float(probs[i])) for i in ordem]


st.title("Bancada de Inferência — MobileNetV2 (Fine-Tuning)")
st.caption(
    "Avaliação experimental em CPU com entrada 128x128 (RGB) e normalização ImageNet. "
    f"[Relatórios no GitHub Pages]({GITHUB_PAGES_URL})"
)

checkpoints_existentes = [str(p) for p in CHECKPOINTS_PADRAO if p.exists()]
with st.sidebar:
    st.header("Parâmetros Experimentais")
    if checkpoints_existentes:
        ckpt_escolhido = st.selectbox("Checkpoint (.pth)", checkpoints_existentes)
    else:
        ckpt_escolhido = st.text_input(
            "Caminho do checkpoint (.pth)",
            value=str(CHECKPOINTS_PADRAO[0]),
        )

    st.subheader("Origem dinâmica das classes")
    pasta_classes_input = st.text_input(
        "Pasta com subpastas de classes (opcional)",
        value=pasta_padrao_existente(),
    )
    classes_detectadas = descobrir_classes_em_pasta(pasta_classes_input)
    classes_base = classes_detectadas if classes_detectadas else CLASSES_PADRAO

    if classes_detectadas:
        st.caption(f"Origem dinâmica ativa: {pasta_classes_input}")
    else:
        st.caption("Origem dinâmica indisponível; usando lista padrão das 10 classes.")

    texto_classes = st.text_area(
        "Classes ativas (uma por linha, na ordem do treino)",
        value="\n".join(classes_base),
        height=240,
    )
    classes = [linha.strip() for linha in texto_classes.splitlines() if linha.strip()]

if len(classes) != 10:
    st.warning(f"Configure exatamente 10 classes na barra lateral (atualmente: {len(classes)}).")
    st.stop()

if not Path(ckpt_escolhido).exists():
    st.error(f"Checkpoint não encontrado: {ckpt_escolhido}")
    st.stop()

modelo, device = carregar_modelo(ckpt_escolhido, len(classes))
dados_ref = carregar_metricas_referencia(ckpt_escolhido)
acc_ref = extrair_acuracia_referencia(dados_ref)

col_meta1, col_meta2, col_meta3, col_meta4 = st.columns(4)
col_meta1.metric("Arquitetura", "MobileNetV2 (FT)")
col_meta2.metric("Dispositivo / Input", "CPU / 128x128")
col_meta3.metric("Classes ativas", str(len(classes)))
col_meta4.metric("Acurácia de referência", acc_ref if acc_ref else "94,96% (Win)")

st.divider()

arquivo = st.file_uploader("Envie uma imagem para inferência (JPG, JPEG ou PNG)", type=["jpg", "jpeg", "png"])
if arquivo is not None:
    imagem_original = Image.open(arquivo)
    imagem_rgb = imagem_original.convert("RGB")
    largura, altura = imagem_rgb.size

    col_esq, col_dir = st.columns([1.15, 1])

    with col_esq:
        st.image(imagem_rgb, caption=f"Entrada: {largura}x{altura} px (convertida para 128x128 RGB)", use_container_width=True)

    with col_dir:
        resultados = prever_imagem(imagem_rgb, modelo, device, classes)
        top1_classe, top1_prob = resultados[0]
        top2_classe, top2_prob = resultados[1]
        margem_top1_top2 = (top1_prob - top2_prob) * 100

        st.subheader("Diagnóstico da Predição")
        m1, m2 = st.columns(2)
        m1.metric("Classe prevista (Top-1)", top1_classe, f"{top1_prob * 100:.2f}%")
        m2.metric("Margem sobre Top-2", f"+{margem_top1_top2:.2f} p.p.", f"2º: {top2_classe} ({top2_prob * 100:.2f}%)")

        st.write("**Top-3 hipóteses:**")
        for idx, (nome, prob) in enumerate(resultados[:3], start=1):
            st.write(f"{idx}. **{nome}** — {prob * 100:.2f}%")

    st.divider()
    st.subheader("Distribuição Completa de Probabilidades")
    st.dataframe(
        {
            "Rank": list(range(1, len(resultados) + 1)),
            "Classe": [nome for nome, _ in resultados],
            "Probabilidade (%)": [round(prob * 100, 2) for _, prob in resultados],
        },
        use_container_width=True,
        hide_index=True,
    )
