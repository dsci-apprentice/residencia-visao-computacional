import json
from pathlib import Path
import platform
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

BASE_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cpu")
SISTEMA_ATUAL = platform.system().lower()

GITHUB_PAGES_URL = "https://dsci-apprentice.github.io/residencia-visao-computacional/"

CHECKPOINT_PADRAO = (
    BASE_DIR
    / "outputs"
    / SISTEMA_ATUAL
    / "03_fine_tuning"
    / "runs"
    / "run_001"
    / "mobilenet_fine_tuning.pth"
)

# índice do peso linear dentro de classifier[1]
CHAVE_CAMADA_FINAL = "classifier.1.1.weight"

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
    BASE_DIR / "dados_reorganizados/train",
    Path.home()
    / ".cache/kagglehub/datasets/gpiosenka/cats-in-the-wild-image-classification/versions/1/train",
]

TRANSFORMACAO = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

def descobrir_checkpoints() -> list[str]:
    pasta_outputs = BASE_DIR / "outputs"
    if not pasta_outputs.is_dir():
        return []
    return [str(p) for p in sorted(pasta_outputs.rglob("*.pth")) if p.is_file()]

def descobrir_classes_em_pasta(caminho_pasta: str) -> list[str] | None:
    if not caminho_pasta.strip():
        return None
    pasta = Path(caminho_pasta.strip())
    if not pasta.is_dir():
        return None
    subpastas = sorted(item.name for item in pasta.iterdir() if item.is_dir())
    return subpastas if subpastas else None

def pasta_padrao_existente() -> str:
    for candidata in PASTAS_CLASSES_CANDIDATAS:
        if candidata.is_dir():
            return str(candidata)
    return str(PASTAS_CLASSES_CANDIDATAS[0])

def carregar_metricas_referencia(caminho_checkpoint: str) -> dict | None:
    pasta_ckpt = Path(caminho_checkpoint).parent
    candidatos = (
        pasta_ckpt / "10_relatorio_fine_tuning.json",
        pasta_ckpt / "09_relatorio_transfer_learning.json",
        pasta_ckpt / "06_tempo_treino.json",
    )
    relatorio_json = next((p for p in candidatos if p.is_file()), None)
    if relatorio_json is None:
        return None
    try:
        return json.loads(relatorio_json.read_text(encoding="utf-8"))
    except Exception:
        return None

def extrair_acuracia_referencia(dados_json: dict | None) -> str | None:
    if not isinstance(dados_json, dict):
        return None
    chaves = (
        "melhor_acuracia_validacao_pct",
        "acuracia_teste",
        "test_accuracy",
        "acuracia_validacao",
        "val_accuracy",
        "acuracia",
    )
    for chave in chaves:
        valor = dados_json.get(chave)
        if isinstance(valor, (int, float)):
            pct = valor * 100 if valor <= 1.0 else valor
            return f"{pct:.2f}%"
    return None

@st.cache_resource
def carregar_estado(caminho_checkpoint: str):
    # impede execução de código embutido no checkpoint
    estado = torch.load(caminho_checkpoint, map_location=DEVICE, weights_only=True)
    if isinstance(estado, dict) and "model_state_dict" in estado:
        estado = estado["model_state_dict"]
    return estado

def inferir_num_classes(estado) -> int | None:
    if not isinstance(estado, dict):
        return None
    tensor = estado.get(CHAVE_CAMADA_FINAL)
    if tensor is None or not hasattr(tensor, "shape"):
        return None
    return int(tensor.shape[0])

def obter_num_classes(caminho_checkpoint: str) -> int | None:
    if not Path(caminho_checkpoint).is_file():
        return None
    try:
        return inferir_num_classes(carregar_estado(caminho_checkpoint))
    except Exception:
        return None

@st.cache_resource
def carregar_modelo(caminho_checkpoint: str, num_classes: int):
    modelo = models.mobilenet_v2(weights=None)
    in_features = modelo.classifier[1].in_features
    modelo.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    modelo.load_state_dict(carregar_estado(caminho_checkpoint))
    modelo.to(DEVICE)
    modelo.eval()
    return modelo

def prever_imagem(imagem: Image.Image, modelo, classes: list[str]):
    tensor = TRANSFORMACAO(imagem).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probs = torch.softmax(modelo(tensor), dim=1).squeeze(0).cpu().numpy()
    ordem = np.argsort(probs)[::-1]
    return [(classes[i], float(probs[i])) for i in ordem]


st.title("Bancada de Inferência — MobileNetV2 (Fine-Tuning)")
st.caption(
    "Avaliação experimental em CPU com entrada 128x128 (RGB) e normalização ImageNet. "
    f"[Relatórios no GitHub Pages]({GITHUB_PAGES_URL})"
)

checkpoints_existentes = descobrir_checkpoints()
with st.sidebar:
    st.header("Parâmetros Experimentais")
    if checkpoints_existentes:
        indice_padrao = 0
        padrao_str = str(CHECKPOINT_PADRAO)
        if padrao_str in checkpoints_existentes:
            indice_padrao = checkpoints_existentes.index(padrao_str)
        ckpt_escolhido = st.selectbox(
            "Checkpoint (.pth)",
            checkpoints_existentes,
            index=indice_padrao,
        )
    else:
        ckpt_escolhido = st.text_input(
            "Caminho do checkpoint (.pth)",
            value=str(CHECKPOINT_PADRAO),
        )

    num_classes_ckpt = obter_num_classes(ckpt_escolhido)
    num_classes_esperado = num_classes_ckpt if num_classes_ckpt else len(CLASSES_PADRAO)

    st.subheader("Origem dinâmica das classes")
    pasta_classes_input = st.text_input(
        "Pasta com subpastas de classes (opcional)",
        value=pasta_padrao_existente(),
    )
    classes_detectadas = descobrir_classes_em_pasta(pasta_classes_input)
    if classes_detectadas:
        classes_base = classes_detectadas
    elif num_classes_esperado == len(CLASSES_PADRAO):
        classes_base = CLASSES_PADRAO
    else:
        classes_base = [f"CLASSE_{i}" for i in range(num_classes_esperado)]

    if classes_detectadas:
        st.caption(f"Origem dinâmica ativa: {pasta_classes_input}")
        # avisa se a ordem/caixa local diferir da lista de referência do treino
        if [c.casefold() for c in classes_detectadas] != [c.casefold() for c in CLASSES_PADRAO]:
            st.warning("As subpastas locais diferem das classes padrão; confira a ordem antes de inferir.")
    else:
        st.caption(
            f"Origem dinâmica indisponível; usando lista padrão de {len(classes_base)} classes."
        )

    texto_classes = st.text_area(
        "Classes ativas (uma por linha, na ordem do treino)",
        value="\n".join(classes_base),
        height=240,
    )
    classes = [linha.strip() for linha in texto_classes.splitlines() if linha.strip()]

if not classes:
    st.warning("Configure ao menos uma classe na barra lateral.")
    st.stop()

if num_classes_ckpt is not None and len(classes) != num_classes_ckpt:
    st.warning(
        f"O checkpoint espera {num_classes_ckpt} classes, mas há {len(classes)} configuradas."
    )
    st.stop()

if not Path(ckpt_escolhido).is_file():
    st.error(f"Checkpoint não encontrado: {ckpt_escolhido}")
    st.stop()

try:
    modelo = carregar_modelo(ckpt_escolhido, len(classes))
except Exception as erro:
    st.error(f"Não foi possível carregar o checkpoint: {erro}")
    st.stop()

dados_ref = carregar_metricas_referencia(ckpt_escolhido)
acc_ref = extrair_acuracia_referencia(dados_ref)

col_meta1, col_meta2, col_meta3, col_meta4 = st.columns(4)
col_meta1.metric("Arquitetura", "MobileNetV2 (FT)")
col_meta2.metric("Dispositivo / Input", "CPU / 128x128")
col_meta3.metric("Classes ativas", str(len(classes)))
col_meta4.metric("Acurácia de validação", acc_ref if acc_ref else "Indisponível")

st.divider()

arquivo = st.file_uploader(
    "Envie uma imagem para inferência (JPG, JPEG ou PNG)",
    type=["jpg", "jpeg", "png"],
)

imagem_rgb = None
if arquivo is not None:
    try:
        imagem_rgb = Image.open(arquivo).convert("RGB")
    except Exception:
        st.error("Não foi possível abrir a imagem. Envie um arquivo JPG ou PNG válido.")

if imagem_rgb is not None:
    largura, altura = imagem_rgb.size

    col_esq, col_dir = st.columns([1.15, 1])

    with col_esq:
        st.image(
            imagem_rgb,
            caption=f"Entrada: {largura}x{altura} px (convertida para 128x128 RGB)",
            use_container_width=True,
        )

    with col_dir:
        resultados = prever_imagem(imagem_rgb, modelo, classes)
        top1_classe, top1_prob = resultados[0]
        top2_classe, top2_prob = resultados[1] if len(resultados) > 1 else ("—", 0.0)
        margem_top1_top2 = (top1_prob - top2_prob) * 100

        st.subheader("Diagnóstico da Predição")
        m1, m2 = st.columns(2)
        m1.metric("Classe prevista (Top-1)", top1_classe, f"{top1_prob * 100:.2f}%")
        m2.metric(
            "Margem sobre Top-2",
            f"+{margem_top1_top2:.2f} p.p.",
            f"2º: {top2_classe} ({top2_prob * 100:.2f}%)",
        )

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