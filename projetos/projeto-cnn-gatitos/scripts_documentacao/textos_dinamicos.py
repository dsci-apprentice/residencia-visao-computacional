# gera os textos do relatório a partir dos jsons, sem conclusões fixas

LIMITE_AMOSTRA = 30  # abaixo disso, o percentual externo é só ilustrativo


def fmt(valor, decimais=2, sinal=False):
    # formata número no padrão pt-BR
    num = float(valor)
    texto = f"{abs(num):,.{decimais}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    if num < 0:
        return f"-{texto}"
    return f"+{texto}" if sinal and num > 0 else texto


def paragrafos_arquitetura(ab):
    # compara a melhor abordagem com a CNN do zero
    cnn = ab["cnn"]
    melhor = max(ab.values(), key=lambda a: a["accVal"])
    frases = [
        f"O melhor resultado de validação foi do <strong>{melhor['nome']}</strong>, com "
        f"<strong>{fmt(melhor['accVal'])}%</strong> na época {melhor['melhorEpoca']} de {melhor['epocasExec']}."
    ]
    if melhor is cnn:
        frases.append("A CNN treinada do zero foi a melhor abordagem nesta execução.")
    else:
        ganho = melhor["accVal"] - cnn["accVal"]
        frases.append(
            f"Em relação à CNN do zero ({fmt(cnn['accVal'])}%), o ganho é de "
            f"<strong>{fmt(ganho, sinal=True)} p.p.</strong>."
        )
    return frases


def paragrafos_custo(ab):
    # aponta menor e maior tempo e sinaliza anomalia
    rapida = min(ab.values(), key=lambda a: a["tempoMin"])
    lenta = max(ab.values(), key=lambda a: a["tempoMin"])
    frases = [
        f"O menor tempo total foi do <strong>{rapida['nome']}</strong> ({fmt(rapida['tempoMin'])} min) "
        f"e o maior do <strong>{lenta['nome']}</strong> ({fmt(lenta['tempoMin'])} min)."
    ]
    if ab["tl"]["tempoMin"] > ab["ft"]["tempoMin"]:
        frases.append(
            "O Transfer Learning levou mais tempo que o Fine-Tuning, o que contraria a expectativa "
            "de backbone congelado mais rápido. Vale checar a carga da máquina durante a execução."
        )
    return frases


def paragrafos_convergencia(ab):
    # sinaliza pico na última época
    frases = []
    for a in ab.values():
        if a["melhorEpoca"] == a["epocasExec"]:
            frases.append(
                f"<strong>{a['nome']}</strong> atingiu o pico na última época ({a['melhorEpoca']}/{a['epocasExec']}), "
                "com a validação ainda subindo. Mais épocas podem mudar o resultado."
            )
        else:
            frases.append(
                f"<strong>{a['nome']}</strong> atingiu o pico na época {a['melhorEpoca']} de {a['epocasExec']}."
            )
    return frases


def paragrafos_teste(teste):
    # resume o split de teste da CNN
    return [
        f"No conjunto de teste, a CNN acertou <strong>{fmt(teste['acuracia_pct'])}%</strong> "
        f"({teste['total_acertos']} de {teste['total_imagens']} imagens)."
    ]


def paragrafos_externo(ext):
    # descreve o teste externo, com alerta de amostra pequena e confiança
    dev, out = ext["dev"], ext["ext"]
    frases = []
    if out["acuracia_percentual"] is None:
        frases.append("Nenhuma imagem externa tem rótulo compatível com as classes do modelo, então não há acurácia externa.")
    else:
        frases.append(
            f"No conjunto externo, {out['total_classes_comparaveis']} imagens têm rótulo compatível e a acurácia foi de "
            f"<strong>{fmt(out['acuracia_percentual'])}%</strong>."
        )
    if min(dev["total_classes_comparaveis"], out["total_classes_comparaveis"]) < LIMITE_AMOSTRA:
        frases.append(
            "A amostra é pequena: cada imagem pesa vários pontos percentuais. "
            "Os números servem como ilustração, não como medida de generalização."
        )
    if out["confianca_media_percentual"] > dev["confianca_media_percentual"]:
        frases.append(
            f"A confiança média é maior no externo ({fmt(out['confianca_media_percentual'])}% contra "
            f"{fmt(dev['confianca_media_percentual'])}%), mas confiança não é acerto: "
            "o modelo também erra com alta confiança."
        )
    return frases


def paragrafos_incompativeis(inferencias):
    # lista rótulos externos que não coincidem com as classes do modelo
    pares = sorted({(r["classe_real"], r["classe_predita"]) for r in inferencias if not r["classes_compativeis"]})
    if not pares:
        return []
    lista = ", ".join(f"<code>{real}</code> → <code>{pred}</code>" for real, pred in pares)
    return [
        f"Rótulos sem correspondência literal com o modelo: {lista}. "
        "Essas imagens ficam fora da acurácia externa. Se representam a mesma espécie, o acerto é semântico "
        "e exige um mapeamento explícito de sinônimos."
    ]


def limitacoes(ambiente, dispositivo, ext):
    # limitações derivadas dos próprios dados
    return [
        f"Execução em <code>{dispositivo}</code> no ambiente {ambiente}.",
        "A acurácia de validação é a mesma métrica usada para escolher o checkpoint, por isso tende a ser otimista.",
        f"Teste externo com seed {ext['seed']} e {ext['dev']['total_imagens']} imagens por origem. "
        "Não substitui a avaliação com o conjunto externo completo.",
    ]


def gerar_textos(ab, teste, ext, dispositivo, ambiente, comando):
    # ponto de entrada: devolve todos os blocos de texto do relatório
    return {
        "arquitetura": paragrafos_arquitetura(ab),
        "custo": paragrafos_custo(ab),
        "convergencia": paragrafos_convergencia(ab),
        "teste": paragrafos_teste(teste),
        "externo": paragrafos_externo(ext),
        "incompativeis": paragrafos_incompativeis(ext["inferencias"]),
        "limitacoes": limitacoes(ambiente, dispositivo, ext),
        "regeneracao": f"Gerado por <code>{comando}</code> a partir de <code>outputs/{ambiente}/</code>.",
    }