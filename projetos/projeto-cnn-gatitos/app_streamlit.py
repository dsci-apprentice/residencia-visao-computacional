import json
import platform
from pathlib import Path
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# caminhos base ancorados no diretório do script
BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
DADOS_DIR = BASE_DIR / "dados_reorganizados" / "train"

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

st.set_page_config(
    page_title="Bancada de Inferência — MobileNetV2",
    layout="centered",
)

def listar_checkpoints() -> list[Path]:
    # busca checkpoints .pth disponíveis sob outputs/
    if not OUTPUTS_DIR.exists():
        return []
    return sorted(OUTPUTS_DIR.rglob("*.pth"))

def selecionar_checkpoint_padrao(checkpoints: list[Path]) -> int:
    # prioriza o so atual e faz fallback para windows no streamlit linux
    if not checkpoints:
        return 0

    so_atual = "windows" if platform.system().lower() == "windows" else "linux"
    alvo = (
        OUTPUTS_DIR
        / so_atual
        / "03_fine_tuning"
        / "runs"
        / "run_001"
        / "mobilenet_fine_tuning.pth"
    )
    if alvo in checkpoints:
        return checkpoints.index(alvo)

    alvo_win = (
        OUTPUTS_DIR
        / "windows"
        / "03_fine_tuning"
        / "runs"
        / "run_001"
        / "mobilenet_fine_tuning.pth"
    )
    if alvo_win in checkpoints:
        return checkpoints.index(alvo_win)

    return 0

def carregar_classes() -> tuple[list[str], str | None]:
    # lê subpastas locais e sinaliza divergência em relação ao mapeamento padrão
    if DADOS_DIR.exists():
        subpastas = sorted([p.name for p in DADOS_DIR.iterdir() if p.is_dir()])
        if subpastas:
            aviso = None
            if [c.lower() for c in subpastas] != [c.lower() for c in CLASSES_PADRAO]:
                aviso = (
                    "As subpastas locais de classes diferem da ordem/nomes de "
                    "`CLASSES_PADRAO`. Verifique se o checkpoint foi treinado "
                    "com esse mesmo mapeamento."
                )
            elif subpastas != CLASSES_PADRAO:
                aviso = (
                    "A caixa (maiúsculas/minúsculas) das subpastas locais difere "
                    "de `CLASSES_PADRAO`."
                )
            return subpastas, aviso

    return CLASSES_PADRAO.copy(), None

def ler_acuracia_validacao(checkpoint_path: Path) -> str | None:
    # normaliza fração (0-1) ou percentual no relatório json do run
    relatorio_path = checkpoint_path.parent / "10_relatorio_fine_tuning.json"
    if not relatorio_path.exists():
        return None

    try:
        dados = json.loads(relatorio_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    for chave in ("acuracia_validacao", "best_val_acc", "melhor_acuracia_validacao"):
        valor = dados.get(chave)
        if isinstance(valor, (int, float)):
            if valor <= 1.0:
                valor *= 100.0
            return f"{valor:.2f}%"
    return None

@st.cache_resource
def carregar_modelo(checkpoint_path_str: str) -> tuple[nn.Module, int]:
    # carrega state_dict em cpu com weights_only=True
    checkpoint_path = Path(checkpoint_path_str)
    state_dict = torch.load(
        checkpoint_path,
        map_location=torch.device("cpu"),
        weights_only=True,
    )

    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]

    # detecta cabeça sequencial em classifier[1] (ex.: Dropout + Linear -> classifier.1.1.*)
    usa_seq_head = any(k.startswith("classifier.1.1.") for k in state_dict)
    num_classes = len(CLASSES_PADRAO)

    for chave, tensor in state_dict.items():
        if chave in (
            "classifier.1.1.weight",
            "classifier.1.weight",
            "classifier.weight",
        ):
            num_classes = int(tensor.shape[0])
            break

    modelo = models.mobilenet_v2(weights=None)
    if usa_seq_head:
        dropout_p = 0.2
        if "classifier.1.0.p" in state_dict:
            dropout_p = float(state_dict["classifier.1.0.p"])
        modelo.classifier[1] = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(modelo.last_channel, num_classes),
        )
    else:
        modelo.classifier[1] = nn.Linear(modelo.last_channel, num_classes)

    modelo.load_state_dict(state_dict)
    modelo.eval()
    return modelo, num_classes

def preprocessar_imagem(imagem: Image.Image) -> torch.Tensor:
    # normalização imagenet em 128x128 rgb
    transformacao = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    return transformacao(imagem.convert("RGB")).unsqueeze(0)

st.title("Bancada de Inferência — MobileNetV2 (Fine-Tuning)")
st.markdown(
    "Avaliação experimental em CPU com entrada 128x128 (RGB) e normalização ImageNet. "
    "[Relatórios no GitHub Pages](https://dsci-apprentice.github.io/residencia-visao-computacional/)"
)

checkpoints = listar_checkpoints()
if not checkpoints:
    st.error(
        f"Nenhum checkpoint `.pth` encontrado em `{OUTPUTS_DIR}`. "
        "Verifique se o modelo foi versionado na pasta `outputs/`."
    )
    st.stop()

idx_padrao = selecionar_checkpoint_padrao(checkpoints)
checkpoint_selecionado = st.selectbox(
    "Checkpoint selecionado",
    options=checkpoints,
    index=idx_padrao,
    format_func=lambda p: str(p.relative_to(BASE_DIR)).replace("\\", "/"),
)

acuracia_val = ler_acuracia_validacao(checkpoint_selecionado)
if acuracia_val is not None:
    st.caption(f"Acurácia de validação registrada no relatório: **{acuracia_val}**")

classes, aviso_classes = carregar_classes()
if aviso_classes:
    st.warning(aviso_classes)

try:
    modelo, num_classes_ckpt = carregar_modelo(str(checkpoint_selecionado))
except Exception as erro:
    st.error(f"Erro ao carregar o checkpoint: {erro}")
    st.stop()

if len(classes) != num_classes_ckpt:
    st.warning(
        f"Divergência no número de classes: o checkpoint espera **{num_classes_ckpt}**, "
        f"mas a configuração atual carregou **{len(classes)}**. "
        "A predição foi interrompida para evitar rótulos incorretos."
    )
    st.stop()

arquivo = st.file_uploader(
    "Envie uma imagem de felino selvagem (JPG, JPEG ou PNG)",
    type=["jpg", "jpeg", "png"],
)

if arquivo is not None:
    imagem = Image.open(arquivo)
    st.image(imagem, caption="Imagem enviada", use_container_width=True)

    # inferência sem gradiente no checkpoint selecionado
    tensor_entrada = preprocessar_imagem(imagem)
    with torch.no_grad():
        logits = modelo(tensor_entrada)
        probabilidades = torch.softmax(logits, dim=1)[0]

    valores, indices = torch.topk(probabilidades, k=min(3, len(classes)))
    top1_prob = float(valores[0]) * 100.0
    top1_classe = classes[int(indices[0])]
    margem = (
        (float(valores[0]) - float(valores[1])) * 100.0 if len(valores) > 1 else top1_prob
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Predição (Top-1)", top1_classe)
    col2.metric("Confiança Top-1", f"{top1_prob:.2f}%")
    col3.metric("Margem sobre Top-2", f"{margem:.2f} p.p.")

    st.subheader("Top-3 predições")
    for rank, (prob, idx) in enumerate(zip(valores, indices), start=1):
        st.write(f"**{rank}. {classes[int(idx)]}** — {float(prob) * 100.0:.2f}%")

    with st.expander("Distribuição completa de probabilidades"):
        dados_dist = {
            classes[i]: float(probabilidades[i]) * 100.0
            for i in range(len(classes))
        }
        for classe, pct in sorted(dados_dist.items(), key=lambda x: x[1], reverse=True):
            st.write(f"- {classe}: {pct:.2f}%")