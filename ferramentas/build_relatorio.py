"""Gera Relatorio_M3_Nilson_Andrey.docx (padrao ABNT, mesma estrutura da M2) a partir dos resultados."""
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import os
PASTA = Path(os.environ.get("M3_PASTA", r"C:\Users\nilson.hoffmann\TRUST_TECH\TrabalhoM3"))
FIG = PASTA / "figuras"
R = json.loads((FIG / "resumo_resultados.json").read_text(encoding="utf-8"))
CONFIG = json.loads((PASTA / "modelo_m3" / "config.json").read_text(encoding="utf-8"))
SAIDA = PASTA / "Relatorio_M3_Nilson_Andrey.docx"

NOMES = {"nearest": "Vizinho", "bilinear": "Bilinear", "bicubic": "Bicúbica", "lanczos": "Lanczos",
         "espcn": "ESPCN", "fsrcnn": "FSRCNN"}


def br(x, casas=2):
    # formato brasileiro; sinal de menos tipográfico (não quebra a linha como o hífen)
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "−")


def pct(x, casas=2):
    return br(x * 100, casas) + " %"


def res(tipo, metodo, escala):
    return next(r for r in R["resultados"] if r["tipo"] == tipo and r["metodo"] == metodo and r["escala"] == escala)


SR = R["metodo_sr"]
NSR = NOMES[SR]
q = R["qualidade_upscaling"]
cnn32, cnnb, cnns = res("CNN própria", None, 1), res("CNN própria", "bicubic", 2), res("CNN própria", SR, 2)
mn32, mnb, mns = res("MobileNetV2", None, 1), res("MobileNetV2", "bicubic", 3), res("MobileNetV2", SR, 3)
final = max(R["resultados"], key=lambda r: r["melhor_val"])
pp = lambda a, b: br((a["acuracia_teste"] - b["acuracia_teste"]) * 100, 2)

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.line_spacing = 1.5
st.paragraph_format.space_after = Pt(0)
for s in doc.sections:
    s.top_margin, s.left_margin, s.bottom_margin, s.right_margin = Cm(3), Cm(3), Cm(2), Cm(2)


def par(texto="", negrito=False, centro=False, recuo=True, tamanho=None, italico=False, depois=0, antes=0, espaco=None):
    p = doc.add_paragraph()
    if centro:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if recuo:
            p.paragraph_format.first_line_indent = Cm(1.25)
    p.paragraph_format.space_after = Pt(depois)
    p.paragraph_format.space_before = Pt(antes)
    if espaco:
        p.paragraph_format.line_spacing = espaco
    r = p.add_run(texto)
    r.bold, r.italic = negrito, italico
    if tamanho:
        r.font.size = Pt(tamanho)
    return p


def pagina():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def titulo(texto, nivel=1):
    p = doc.add_paragraph(style=f"Heading {nivel}")
    r = p.add_run(texto)
    r.font.name, r.font.size, r.bold = "Times New Roman", Pt(12), True
    r.font.color.rgb = RGBColor(0, 0, 0)
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    p.paragraph_format.space_before = Pt(18 if nivel == 1 else 12)
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.line_spacing = 1.5
    return p


def fonte():
    par("Fonte: elaborado pelos autores (2026).", centro=True, tamanho=10, depois=10, espaco=1.0)


def legenda(texto):
    p = par(texto, centro=True, tamanho=10, antes=6, depois=3, espaco=1.0)
    p.paragraph_format.keep_with_next = True      # legenda não fica separada da figura/tabela


def manter_junto(tabela_docx):
    # Impede a tabela (ou bloco de código) de ser partida entre páginas.
    for linha in tabela_docx.rows:
        for celula in linha.cells:
            for p in celula.paragraphs:
                p.paragraph_format.keep_with_next = True
                p.paragraph_format.keep_together = True


def figura(n, texto, arquivo, largura=15):
    legenda(f"Figura {n} – {texto}")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / arquivo), width=Cm(largura))
    fonte()


def borda_celula(celula, **lados):
    tcPr = celula._tc.get_or_add_tcPr()
    bordas = OxmlElement("w:tcBorders")
    for lado, valor in lados.items():
        e = OxmlElement(f"w:{lado}")
        e.set(qn("w:val"), valor)
        e.set(qn("w:sz"), "8")
        e.set(qn("w:color"), "000000")
        bordas.append(e)
    tcPr.append(bordas)


def tabela(n, texto, cabecalho, linhas, larguras=None):
    legenda(f"Tabela {n} – {texto}")
    t = doc.add_table(rows=1 + len(linhas), cols=len(cabecalho))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, linha in enumerate([cabecalho] + linhas):
        for j, valor in enumerate(linha):
            c = t.cell(i, j)
            c.text = ""
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(str(valor))
            run.font.size = Pt(10)
            run.bold = i == 0
            lados = {"left": "nil", "right": "nil"}
            if i == 0:
                lados.update(top="single", bottom="single")
            if i == len(linhas):
                lados["bottom"] = "single"
            borda_celula(c, **lados)
            if larguras:
                c.width = Cm(larguras[j])
    manter_junto(t)
    fonte()


def codigo(n, texto, conteudo):
    legenda(f"Código {n} – {texto}")
    t = doc.add_table(rows=1, cols=1)
    c = t.cell(0, 0)
    sombra = OxmlElement("w:shd")
    sombra.set(qn("w:val"), "clear")
    sombra.set(qn("w:fill"), "F2F2F2")
    c._tc.get_or_add_tcPr().append(sombra)
    borda_celula(c, left="single", top="nil", bottom="nil", right="nil")
    c.text = ""
    p = c.paragraphs[0]
    p.paragraph_format.line_spacing = 1.0
    run = p.add_run(conteudo.strip("\n"))
    run.font.name, run.font.size = "Courier New", Pt(8)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Courier New")
    manter_junto(t)
    fonte()


def campo(paragrafo, instrucao):
    r = paragrafo.add_run()
    for tipo, texto in (("begin", None), (None, instrucao), ("separate", None), ("end", None)):
        if tipo:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), tipo)
        else:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = texto
        r._r.append(e)


def alinea(texto):
    p = par(texto, recuo=False)
    p.paragraph_format.left_indent = Cm(1.25)


# ============================================================ capa
for linha in ("UNIVERSIDADE DO VALE DO ITAJAÍ", "ESCOLA POLITÉCNICA", "CURSO DE CIÊNCIA DA COMPUTAÇÃO"):
    par(linha, negrito=True, centro=True, espaco=1.15)
for _ in range(5):
    par()
par("NILSON", centro=True, espaco=1.15)
par("ANDREY", centro=True, espaco=1.15)
for _ in range(6):
    par()
par("CLASSIFICAÇÃO DE IMAGENS COM REDES NEURAIS CONVOLUCIONAIS E UPSCALING:", negrito=True, centro=True, espaco=1.15)
par(f"comparação entre interpolação bicúbica e super-resolução {NSR} no CIFAR-10", centro=True, espaco=1.15)
for _ in range(10):
    par()
par("ITAJAÍ", centro=True, espaco=1.15)
par("2026", centro=True, espaco=1.15)
pagina()

# ============================================================ folha de rosto
par("NILSON", centro=True, espaco=1.15)
par("ANDREY", centro=True, espaco=1.15)
for _ in range(8):
    par()
par("CLASSIFICAÇÃO DE IMAGENS COM REDES NEURAIS CONVOLUCIONAIS E UPSCALING:", negrito=True, centro=True, espaco=1.15)
par(f"comparação entre interpolação bicúbica e super-resolução {NSR} no CIFAR-10", centro=True, espaco=1.15)
for _ in range(3):
    par()
p = par("Relatório técnico apresentado como requisito parcial para aprovação na disciplina de Processamento de "
        "Imagens do Curso de Ciência da Computação da Escola Politécnica da Universidade do Vale do Itajaí.",
        recuo=False, tamanho=11, espaco=1.0, depois=10)
p.paragraph_format.left_indent = Cm(8)
p = par("Professor: Felipe Viel.", recuo=False, tamanho=11, espaco=1.0)
p.paragraph_format.left_indent = Cm(8)
for _ in range(9):
    par()
par("ITAJAÍ", centro=True, espaco=1.15)
par("2026", centro=True, espaco=1.15)
pagina()

# ============================================================ resumo
modo = ("o conjunto de treino completo" if R["modo_completo"]
        else f"um recorte estratificado de {br(R['n_treino'] + R['n_val'], 0)} imagens do treino, por falta de GPU")
par("RESUMO", negrito=True, centro=True, depois=12)
par(f"Este relatório apresenta o Projeto M3 da disciplina de Processamento de Imagens, que investiga se o upscaling "
    f"de imagens pequenas facilita a classificação por redes neurais convolucionais (CNN). Foi usado o CIFAR-10, com "
    f"imagens de 32 × 32 pixels em 10 classes, mantendo a divisão oficial e avaliando no teste completo de "
    f"{br(R['n_teste'], 0)} imagens; o treino usou {modo}. Como pré-processamento, foram aplicados suavização "
    f"Gaussiana antes da redução para 32 × 32 (anti-aliasing), CLAHE na luminância, avaliado por validação, e "
    f"normalização com aumento de dados. Seis técnicas de upscaling da OpenCV foram comparadas por PSNR, SSIM e tempo "
    f"no protocolo 16 → 32 pixels; a super-resolução {NSR} obteve {br(q[SR]['psnr'])} dB e SSIM {br(q[SR]['ssim'], 3)}, "
    f"contra {br(q['bicubic']['psnr'])} dB e {br(q['bicubic']['ssim'], 3)} da interpolação bicúbica. Uma CNN própria e "
    f"uma MobileNetV2 pré-treinada foram treinadas sem upscaling e com upscaling bicúbico e {NSR}. Na MobileNetV2, a "
    f"acurácia de teste passou de {pct(mn32['acuracia_teste'])} em 32 × 32 para {pct(mns['acuracia_teste'])} com "
    f"{NSR} × 3 e {pct(mnb['acuracia_teste'])} com bicúbica × 3; na CNN própria, de {pct(cnn32['acuracia_teste'])} para "
    f"{pct(cnns['acuracia_teste'])} e {pct(cnnb['acuracia_teste'])} com fator 2. O modelo final, {final['tipo']} com "
    f"{final['upscaling']}, alcançou {pct(final['acuracia_teste'])} no teste e foi usado na inferência de imagens "
    f"externas e pela câmera do computador. O upscaling foi decisivo para a rede pré-treinada, na qual a "
    f"super-resolução também superou a interpolação bicúbica, e praticamente não alterou a CNN treinada do zero.",
    recuo=False, espaco=1.0)
par()
p = par("", recuo=False, espaco=1.0)
p.add_run("Palavras-chave: ").bold = True
p.add_run("redes neurais convolucionais; upscaling; super-resolução; CIFAR-10; transfer learning.")
pagina()

# ============================================================ sumário
par("SUMÁRIO", negrito=True, centro=True, depois=12)
campo(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')

# ============================================================ seção textual (numeração de página)
secao = doc.add_section(WD_SECTION.NEW_PAGE)
secao.header.is_linked_to_previous = False
cab = secao.header.paragraphs[0]
cab.alignment = WD_ALIGN_PARAGRAPH.RIGHT
campo(cab, "PAGE")
doc.sections[0].header.is_linked_to_previous = False
doc.sections[0].header.paragraphs[0].text = ""

# ------------------------------------------------------------ 1 introdução
titulo("1 INTRODUÇÃO")
par("A classificação de imagens é uma das tarefas centrais da visão computacional e, desde o trabalho de Krizhevsky, "
    "Sutskever e Hinton (2012), é dominada pelas redes neurais convolucionais (CNN), que aprendem diretamente dos "
    "pixels filtros hierárquicos de bordas, texturas e partes de objetos. O desempenho dessas redes, porém, depende da "
    "resolução da entrada: em imagens muito pequenas, bordas e texturas ocupam um ou dois pixels, e as camadas de "
    "redução de resolução (pooling e convoluções com passo) descartam rapidamente a pouca informação espacial existente.")
par("Uma alternativa é o upscaling, que aumenta o tamanho da imagem antes da rede. Ele pode ser feito por interpolação "
    "(vizinho mais próximo, bilinear, bicúbica, Lanczos), que estima os novos pixels por funções fixas dos vizinhos, ou "
    "por super-resolução com redes neurais, como ESPCN (SHI et al., 2016) e FSRCNN (DONG; LOY; TANG, 2016), treinadas "
    "para reconstruir detalhes de alta frequência. Essa etapa é relevante em aplicações como vigilância, medicina e "
    "condução autônoma, em que imagens de baixa resolução precisam ser aproveitadas por algoritmos de reconhecimento.")
titulo("1.1 Enunciado do projeto", 2)
par("O enunciado do Projeto M3 pede: (1) aplicar e justificar filtros e pré-processamentos com a OpenCV; (2) usar uma "
    "CNN para classificar um dos três datasets propostos (CIFAR-10, Fashion-MNIST ou Malaria); (3) escolher uma técnica "
    "de upscaling e comparar o modelo sem e com upscaling; (4) usar 80 % dos dados para treino e 20 % para teste caso o "
    "dataset não venha separado; e (5) mostrar a acurácia no teste, exibindo a imagem usada na inferência e o score, "
    "com meta de pelo menos 80 % de acerto. Como pontuação extra, propõe classificar pela câmera do computador um "
    "objeto pertencente às classes do treino.")
titulo("1.2 Objetivos", 2)
par("O objetivo geral é medir o efeito do upscaling na acurácia de CNNs em imagens de 32 × 32 pixels. Os objetivos "
    "específicos são:")
for texto in ("a) definir uma cadeia de pré-processamento que leve qualquer imagem, inclusive da câmera, ao domínio do CIFAR-10;",
              "b) comparar seis técnicas de upscaling por PSNR, SSIM e tempo de execução;",
              "c) treinar uma CNN própria e uma MobileNetV2 pré-treinada sem upscaling, com interpolação bicúbica e com super-resolução;",
              "d) avaliar o melhor modelo no teste oficial, com matriz de confusão, e usá-lo na inferência de imagens externas e pela câmera."):
    alinea(texto)
par("O restante do relatório está organizado assim: a Seção 2 apresenta a fundamentação teórica; a Seção 3, materiais e "
    "métodos; a Seção 4, os trechos de código mais importantes; a Seção 5, os resultados; a Seção 6, a análise e a "
    "discussão, inclusive dos problemas encontrados; e a Seção 7, a conclusão.")

# ------------------------------------------------------------ 2 fundamentação
titulo("2 FUNDAMENTAÇÃO TEÓRICA")
titulo("2.1 Redes neurais convolucionais", 2)
par("Uma CNN alterna camadas de convolução, que aplicam filtros aprendidos a vizinhanças locais da imagem, com camadas "
    "de redução de resolução, como o max pooling, que mantém o maior valor de cada bloco. As primeiras camadas "
    "respondem a bordas e cores; as mais profundas, a padrões de maior escala. No final, camadas densas e uma função "
    "softmax convertem as características em probabilidades por classe, e a rede é treinada minimizando a entropia "
    "cruzada por descida de gradiente (GOODFELLOW; BENGIO; COURVILLE, 2016). Duas técnicas auxiliares foram usadas: "
    "batch normalization, que normaliza as ativações de cada lote e estabiliza o treino (IOFFE; SZEGEDY, 2015), e "
    "dropout, que desliga neurônios aleatoriamente durante o treino para reduzir o sobreajuste.")
titulo("2.2 Transferência de aprendizado e MobileNetV2", 2)
par("Na transferência de aprendizado, uma rede treinada num conjunto grande, como o ImageNet, é reaproveitada: a camada "
    "de classificação original é trocada por uma nova e a rede é ajustada ao novo problema. A MobileNetV2 (SANDLER et "
    "al., 2018) é uma CNN leve baseada em blocos residuais invertidos com convoluções separáveis em profundidade. Ela "
    "reduz a resolução por um fator total de 32: uma entrada de 224 × 224 gera um mapa final de 7 × 7, mas uma de "
    "32 × 32 gera um mapa de 1 × 1, em que toda a organização espacial se perde. Esse é o principal motivo para "
    "esperar ganho do upscaling numa rede pré-treinada.")
titulo("2.3 Aliasing e suavização antes da redução", 2)
par("Pelo teorema da amostragem, uma imagem só pode ser representada sem perdas numa grade se não tiver frequências "
    "acima da metade da taxa de amostragem (limite de Nyquist). Ao reduzir uma imagem grande para 32 × 32, as altas "
    "frequências não representáveis são rebatidas como padrões falsos, o aliasing. A solução clássica é aplicar um "
    "filtro passa-baixa antes da subamostragem (GONZALEZ; WOODS, 2010), como o filtro Gaussiano, o mesmo princípio de "
    "filtragem estudado no Projeto M2. Neste trabalho, o desvio-padrão do filtro foi ligado ao fator de redução f por "
    "σ = 0,5·f, e a redução foi feita por média de área (INTER_AREA da OpenCV).")
titulo("2.4 Equalização adaptativa de histograma (CLAHE)", 2)
par("A equalização de histograma redistribui as intensidades para aumentar o contraste. O CLAHE (Contrast Limited "
    "Adaptive Histogram Equalization) faz a equalização em blocos da imagem, interpolando entre eles, e limita a "
    "inclinação da função de transferência por um limiar (clipLimit), o que evita amplificar ruído em regiões "
    "homogêneas (ZUIDERVELD, 1994). Para não distorcer as cores, ele foi aplicado apenas ao canal de luminância L do "
    "espaço Lab.")
titulo("2.5 Upscaling por interpolação e por super-resolução", 2)
par("A interpolação estima cada novo pixel a partir dos vizinhos: o vizinho mais próximo copia o pixel mais perto, a "
    "bilinear faz média ponderada de 2 × 2 vizinhos, a bicúbica ajusta polinômios cúbicos em 4 × 4 vizinhos e a de "
    "Lanczos usa uma janela sinc em 8 × 8 vizinhos. Nenhuma delas cria detalhe novo; as de ordem maior apenas produzem "
    "transições mais suaves (GONZALEZ; WOODS, 2010). A super-resolução por redes neurais aprende, a partir de pares de "
    "imagens pequenas e grandes, a reconstruir o detalhe perdido. O ESPCN (SHI et al., 2016) processa a imagem no "
    "tamanho pequeno e, na última camada, reorganiza r² canais em um bloco r × r de pixels (convolução sub-pixel), o "
    "que o torna rápido. O FSRCNN (DONG; LOY; TANG, 2016) também trabalha no tamanho pequeno e amplia com uma "
    "convolução transposta. Ambos estão disponíveis no módulo dnn_superres da OpenCV, indicado no enunciado.")
titulo("2.6 Métricas de avaliação", 2)
par("A qualidade do upscaling foi medida por PSNR e SSIM, as mesmas métricas do Projeto M2. O PSNR mede o erro "
    "quadrático médio em escala logarítmica, PSNR = 10·log₁₀(MAX²/MSE), e o SSIM compara luminância, contraste e "
    "estrutura locais (WANG et al., 2004). A classificação foi medida pela acurácia, a fração de imagens de teste "
    "classificadas corretamente, complementada pela matriz de confusão e por precisão, revocação e F1 por classe.")

# ------------------------------------------------------------ 3 materiais e métodos
titulo("3 MATERIAIS E MÉTODOS")
titulo("3.1 Dataset", 2)
par(f"Foi escolhido o CIFAR-10 (KRIZHEVSKY, 2009), Opção 1 do enunciado: 60.000 imagens coloridas de 32 × 32 pixels em "
    f"10 classes balanceadas (avião, automóvel, pássaro, gato, cervo, cachorro, sapo, cavalo, navio e caminhão). Ele foi "
    f"escolhido por três motivos: o tamanho de 32 × 32 é exatamente o problema que o upscaling tenta resolver; as "
    f"redes de super-resolução da OpenCV foram treinadas em fotografias naturais, como as do CIFAR-10; e as classes "
    f"permitem a pontuação extra com objetos reais (carrinhos, fotos de animais) diante da câmera. O dataset já vem "
    f"dividido em 50.000 imagens de treino e 10.000 de teste, divisão que foi mantida; o teste completo foi usado em "
    f"todas as avaliações. Do treino, 10 % foram separados para validação, como na prática do professor (VIEL, 2026). "
    + ("O treino usou todas as imagens restantes." if R["modo_completo"] else
       f"Por falta de GPU no computador usado, o treino foi feito em CPU sobre um recorte estratificado de "
       f"{br(R['n_treino'] + R['n_val'], 0)} imagens (mesmo número por classe), recurso previsto no enunciado: "
       f"{br(R['n_treino'], 0)} para treino e {br(R['n_val'], 0)} para validação."))
titulo("3.2 Ambiente", 2)
par("A implementação foi feita em Python 3 num Jupyter Notebook pré-executado, compatível com o Google Colab. Foram "
    "usados TensorFlow/Keras para as redes, OpenCV (opencv-contrib-python, série 4.x) para pré-processamento e "
    "upscaling, scikit-image para PSNR e SSIM, scikit-learn para matriz de confusão e relatório por classe, e "
    "Matplotlib para as figuras. A série 5.x da OpenCV substituiu o importador de modelos TensorFlow (.pb) pelo de "
    "ONNX e não lê os modelos de super-resolução do tutorial; por isso o notebook instala a série 4.x quando necessário. "
    "A Tabela 1 resume a origem de cada parte do código.")
tabela(1, "Origem das partes da implementação", ["Etapa", "Implementação", "Referência"], [
    ["Carga e visualização do CIFAR-10", "keras.datasets.cifar10", "Exemplo_CNN.ipynb (VIEL, 2026)"],
    ["Divisão em validação", "índices embaralhados, 10 %", "Prática_CNN_correct.ipynb (VIEL, 2026)"],
    ["CNN própria", "3 blocos Conv + MaxPool, BN, GAP", "Prática_CNN_correct.ipynb + adaptações"],
    ["Rede pré-treinada", "MobileNetV2 (ImageNet)", "Sandler et al. (2018)"],
    ["Anti-aliasing e redução", "cv2.GaussianBlur + cv2.resize", "Gonzalez e Woods (2010)"],
    ["CLAHE", "cv2.createCLAHE no canal L", "Zuiderveld (1994)"],
    ["Upscaling", "cv2.resize e cv2.dnn_superres", "Tutorial dnn_superres (OPENCV, 2026)"],
    ["Curvas e matriz de confusão", "plot_history, confusion_matrix", "Prática_CNN_correct.ipynb (VIEL, 2026)"],
], larguras=[4.2, 5.5, 6.3])
titulo("3.3 Procedimento", 2)
par("O procedimento seguiu as etapas do enunciado:")
for texto in ("a) carga do CIFAR-10, recorte estratificado (se em CPU) e separação da validação;",
              "b) teste do CLAHE: a CNN própria foi treinada em 32 × 32 com e sem CLAHE, e o CLAHE só entraria na cadeia "
              "se não piorasse a acurácia de validação;",
              "c) avaliação de seis métodos de upscaling (vizinho, bilinear, bicúbica, Lanczos, FSRCNN e ESPCN) por PSNR, "
              "SSIM e tempo, reduzindo 1.000 imagens de teste para 16 × 16 e ampliando-as de volta para 32 × 32;",
              "d) ampliação de treino, validação e teste por interpolação bicúbica e pela super-resolução de maior PSNR, "
              "com fator 2 (64 × 64) para a CNN própria e fator 3 (96 × 96) para a MobileNetV2;",
              "e) treino dos seis modelos (duas redes × três entradas) com a mesma semente, o mesmo aumento de dados e "
              "parada antecipada pela acurácia de validação;",
              "f) escolha do modelo final pela maior acurácia de validação, avaliação no teste, matriz de confusão e "
              "inferência em imagens do teste, em fotos externas e pela câmera."):
    alinea(texto)
cnn_ep = "30" if R["modo_completo"] else "12"
mn_ep = "2 + 10" if R["modo_completo"] else "2 + 4"
tabela(2, "Parâmetros de treino", ["Parâmetro", "Valor", "Justificativa"], [
    ["Otimizador", "Adam", "mesmo da prática do professor"],
    ["Taxa de aprendizado", "10⁻³ (CNN e cabeça); 10⁻⁴ (ajuste fino)", "ajuste fino com passo menor preserva o pré-treino"],
    ["Tamanho do lote", "64", "mesmo da prática do professor"],
    ["Épocas (máximo)", f"CNN {cnn_ep}; MobileNetV2 {mn_ep}", "limitadas pelo tempo de treino em CPU" if not R["modo_completo"] else "convergência na validação"],
    ["Parada antecipada", "paciência 4, melhores pesos", "evita sobreajuste e seleciona a melhor época"],
    ["Aumento de dados", "espelhamento horizontal, translação ±10 %", "classes do CIFAR-10 são simétricas na horizontal"],
    ["Fator de upscaling", "2 (CNN) e 3 (MobileNetV2)", "96 px é o menor tamanho com pesos ImageNet publicados"],
    ["Semente", "42", "reprodutibilidade"],
], larguras=[3.8, 5.6, 6.6])
titulo("3.4 Metodologia de análise", 2)
par("Como não existe versão de alta resolução das imagens do CIFAR-10, a qualidade do upscaling foi medida pelo "
    "protocolo usual da área de super-resolução: reduzir a imagem conhecida e compará-la com sua reconstrução. A "
    "comparação de classificação isola o efeito da entrada: em cada rede, os três modelos usam a mesma arquitetura, os "
    "mesmos dados, a mesma semente e as mesmas regras de treino, e só muda a imagem de entrada. A CNN própria usa "
    "global average pooling, o que mantém o mesmo número de parâmetros em 32 e em 64 pixels. Todas as escolhas "
    "(CLAHE, método de super-resolução e modelo final) foram feitas com a validação ou com a avaliação de qualidade, e "
    "nunca com o teste, que ficou reservado para a medida final.")

# ------------------------------------------------------------ 4 desenvolvimento
titulo("4 DESENVOLVIMENTO")
par("Esta seção apresenta os trechos de código centrais. O notebook completo, pré-executado, acompanha este relatório "
    "junto com o script da câmera. Cada função traz em comentário a prática do professor ou a referência de origem.")
titulo("4.1 Pré-processamento", 2)
par("O Código 1 leva qualquer imagem ao formato do CIFAR-10. O recorte quadrado central evita distorcer o objeto; a "
    "suavização Gaussiana, com σ proporcional ao fator de redução, remove as frequências que causariam aliasing; e o "
    "INTER_AREA faz a média de cada bloco. O CLAHE atua só na luminância.")
codigo(1, "Redução com anti-aliasing e CLAHE", r'''
def reduzir_para_cifar(img_rgb, lado=32, suavizar=True):
    quadrado = recorte_quadrado_central(img_rgb)
    fator = quadrado.shape[0] / lado
    if suavizar and fator > 2:
        sigma = 0.5 * fator                          # passa-baixa antes da subamostragem
        quadrado = cv2.GaussianBlur(quadrado, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return cv2.resize(quadrado, (lado, lado), interpolation=cv2.INTER_AREA)

def aplicar_clahe(img_rgb, limite=2.0, grade=4):
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=limite, tileGridSize=(grade, grade)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)
''')
titulo("4.2 Upscaling", 2)
par("O Código 2 segue o tutorial dnn_superres da OpenCV: cria o objeto de super-resolução, lê o modelo .pb e informa "
    "o nome e o fator. Os modelos são guardados num dicionário para não serem relidos a cada imagem. Os métodos de "
    "interpolação usam cv2.resize. A OpenCV trabalha em BGR, por isso há conversão de cor nos dois sentidos.")
codigo(2, "Upscaling por interpolação ou super-resolução", r'''
def obter_sr(metodo, escala):
    if (metodo, escala) not in _modelos_sr:
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(str(PASTA_SR / f"{metodo.upper()}_x{escala}.pb"))
        sr.setModel(metodo, escala)
        _modelos_sr[(metodo, escala)] = sr
    return _modelos_sr[(metodo, escala)]

def upscale(img_rgb, metodo, escala):
    if escala == 1:
        return img_rgb
    if metodo in INTERPOLACOES:
        return cv2.resize(img_rgb, None, fx=escala, fy=escala, interpolation=INTERPOLACOES[metodo])
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(obter_sr(metodo, escala).upsample(bgr), cv2.COLOR_BGR2RGB)
''')
titulo("4.3 CNN própria", 2)
par("O Código 3 parte da CNN da prática do professor (três blocos de convolução e max pooling, camada densa, dropout "
    "0,3 e softmax). Foram acrescentados batch normalization, padding same e global average pooling no lugar do "
    "Flatten, para que a mesma rede aceite 32 e 64 pixels. O aumento de dados e a normalização ficam dentro do modelo; "
    "assim, o modelo salvo recebe a imagem em [0, 255] e a câmera não precisa repetir esses passos.")
codigo(3, "CNN própria", r'''
def criar_cnn(tamanho):
    entrada = layers.Input((tamanho, tamanho, 3))
    x = camadas_aumento()(entrada)                  # RandomFlip + RandomTranslation
    x = layers.Rescaling(1 / 255)(x)
    for filtros in (32, 64, 128):
        x = layers.Conv2D(filtros, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filtros, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    saida = layers.Dense(len(CLASSES), activation="softmax")(x)
    return models.Model(entrada, saida)
''')
titulo("4.4 MobileNetV2 e treino em duas fases", 2)
par("No Código 4, a MobileNetV2 é carregada sem a camada de classificação do ImageNet e recebe uma cabeça nova. Na "
    "primeira fase só a cabeça é treinada, com a base congelada; na segunda, a rede inteira é ajustada com taxa de "
    "aprendizado dez vezes menor. A base é chamada com training=False, para que suas camadas de batch normalization "
    "mantenham as estatísticas do ImageNet durante o ajuste fino.")
codigo(4, "MobileNetV2 pré-treinada e ajuste fino", r'''
base = keras.applications.MobileNetV2(input_shape=(tamanho, tamanho, 3), include_top=False, weights="imagenet")
base.trainable = False
entrada = layers.Input((tamanho, tamanho, 3))
x = camadas_aumento()(entrada)
x = layers.Rescaling(1 / 127.5, offset=-1)(x)       # faixa [-1, 1] do pré-treino
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
modelo = models.Model(entrada, layers.Dense(10, activation="softmax")(x))

compilar(modelo, 1e-3); modelo.fit(..., epochs=EPOCAS_PRE_CABECA)                  # fase 1: cabeça
base.trainable = True
compilar(modelo, 1e-4); modelo.fit(..., epochs=EPOCAS_PRE_AJUSTE, callbacks=[parada])  # fase 2: ajuste fino
''')
titulo("4.5 Inferência com exibição da imagem e do score", 2)
par("O Código 5 aplica a mesma cadeia do treino a qualquer imagem e devolve a classe mais provável. No notebook, a "
    "função também desenha a imagem original, a versão 32 × 32, a versão ampliada e as cinco classes mais prováveis, "
    "com a acurácia do modelo no teste no título. O script webcam_cifar10.py repete essa cadeia em cada quadro da "
    "câmera, lendo do arquivo config.json o método de upscaling e o uso do CLAHE escolhidos no notebook.")
codigo(5, "Inferência", r'''
def preparar_para_modelo(img_rgb):
    pequena = img_rgb if img_rgb.shape[:2] == (32, 32) else reduzir_para_cifar(img_rgb)
    if USAR_CLAHE:
        pequena = aplicar_clahe(pequena)
    return pequena, upscale(pequena, MELHOR["metodo"], MELHOR["escala"])

def classificar(img_rgb, ...):
    pequena, ampliada = preparar_para_modelo(img_rgb)
    probs = modelo_final.predict(ampliada[None].astype("float32"), verbose=0)[0]
    ordem = np.argsort(probs)[::-1][:5]
    ...   # figura: original, 32 x 32, ampliada, top-5 e acurácia no teste
''')

# ------------------------------------------------------------ 5 resultados
titulo("5 RESULTADOS")
titulo("5.1 Dataset e pré-processamento", 2)
par("A Figura 1 mostra amostras do treino. Em 32 × 32, mesmo para uma pessoa, várias imagens são difíceis de "
    "reconhecer, e detalhes como olhos, rodas ou patas ocupam poucos pixels.")
figura(1, "Amostras do treino do CIFAR-10", "amostras_cifar10.png", 11)
par("A Figura 2 mostra a redução de uma foto externa para 32 × 32. Sem filtro, o vizinho mais próximo produz "
    "serrilhado; a suavização Gaussiana seguida de INTER_AREA gera a versão mais fiel, com maior PSNR em relação à "
    "referência.")
figura(2, "Redução de uma foto externa para 32 × 32 com e sem anti-aliasing", "antialiasing.png", 15)
par(f"No teste do CLAHE (Figura 3), a acurácia de validação da CNN própria foi de {pct(R['val_sem_clahe'])} sem CLAHE "
    f"e {pct(R['val_com_clahe'])} com CLAHE. "
    + ("Como não houve piora, o CLAHE entrou na cadeia final." if R["usar_clahe"] else
       "Como o CLAHE piorou a validação, ele ficou fora da cadeia final."))
figura(3, "Imagens do treino sem e com CLAHE", "clahe_amostras.png", 14)
titulo("5.2 Qualidade do upscaling", 2)
ordem_q = ["nearest", "bilinear", "bicubic", "lanczos", "fsrcnn", "espcn"]
tabela(3, "Upscaling × 2 (16 → 32 pixels) em 1.000 imagens de teste", ["Método", "PSNR (dB)", "SSIM", "Tempo (ms/imagem)"],
       [[NOMES[m], br(q[m]["psnr"]), br(q[m]["ssim"], 4), br(q[m]["ms"], 3)] for m in ordem_q], larguras=[4, 3.5, 3.5, 4])
melhor_interp = max(["nearest", "bilinear", "bicubic", "lanczos"], key=lambda m: q[m]["psnr"])
interp = ["nearest", "bilinear", "bicubic", "lanczos"]
ambas_sr_melhores = min(q["espcn"]["psnr"], q["fsrcnn"]["psnr"]) > max(q[m]["psnr"] for m in interp)
frase_sr = ("as duas redes de super-resolução superaram todas as interpolações em PSNR" if ambas_sr_melhores else
            f"a super-resolução {NSR} teve o maior PSNR, mas a margem sobre a melhor interpolação foi pequena")
par(f"A Tabela 3 e a Figura 4 mostram que {frase_sr}. O {NSR} obteve "
    f"{br(q[SR]['psnr'])} dB, {br(q[SR]['psnr'] - q['bicubic']['psnr'])} dB acima da bicúbica e "
    f"{br(q[SR]['psnr'] - q[melhor_interp]['psnr'])} dB acima da melhor interpolação ({NOMES[melhor_interp]}). O tempo "
    f"continuou abaixo de 2 ms por imagem, o que permitiu ampliar todo o conjunto em poucos segundos. Por ter o maior "
    f"PSNR, o {NSR} foi o método de super-resolução usado nos experimentos de classificação.")
figura(4, "PSNR e SSIM dos métodos de upscaling", "qualidade_upscaling.png", 15)
par("A Figura 5 mostra uma imagem de teste ampliada para 96 × 96. O vizinho mais próximo mantém os blocos; a bilinear "
    "e a bicúbica borram as bordas; a super-resolução produz contornos mais nítidos, sem criar detalhes que não existam "
    "na imagem pequena.")
figura(5, "Imagem de teste ampliada para 96 × 96 por cada método", "upscaling_visual.png", 16)
titulo("5.3 Classificação sem e com upscaling", 2)
linhas = [[r["tipo"], r["upscaling"], f"{r['tamanho']} × {r['tamanho']}", pct(r["acuracia_teste"]),
           pct(r["melhor_val"]), str(r["epocas"]), br(r["segundos_treino"] / 60, 1), br(r["ms_inferencia"], 2)]
          for r in R["resultados"]]
tabela(4, f"Acurácia no teste ({br(R['n_teste'], 0)} imagens) e custo de cada experimento",
       ["Rede", "Upscaling", "Entrada", "Acurácia teste", "Melhor val.", "Épocas", "Treino (min)", "ms/imagem"],
       linhas, larguras=[2.6, 2.4, 1.8, 2.1, 1.9, 1.3, 1.9, 1.8])
par(f"A Tabela 4 e a Figura 6 resumem a comparação. Na MobileNetV2, o upscaling elevou a acurácia de "
    f"{pct(mn32['acuracia_teste'])} para {pct(mnb['acuracia_teste'])} com bicúbica × 3 ({pp(mnb, mn32)} pontos "
    f"percentuais) e para {pct(mns['acuracia_teste'])} com {NSR} × 3 ({pp(mns, mn32)} p.p.). Na CNN própria, a acurácia "
    f"passou de {pct(cnn32['acuracia_teste'])} para {pct(cnnb['acuracia_teste'])} com bicúbica × 2 ({pp(cnnb, cnn32)} "
    f"p.p.) e {pct(cnns['acuracia_teste'])} com {NSR} × 2 ({pp(cnns, cnn32)} p.p.).")
figura(6, "Acurácia no teste sem e com upscaling", "comparacao_acuracia.png", 15.5)
par("A Figura 7 mostra as curvas de treino. Na MobileNetV2 com entrada de 32 × 32, a acurácia de validação fica "
    "bem abaixo das versões ampliadas desde a primeira época e não acompanha a de treino, o que indica que a "
    "limitação vem da resolução da entrada e não do número de épocas. Nas versões de 96 × 96, a acurácia de treino "
    f"passa de 90 % no ajuste fino; com a bicúbica, a perda de validação volta a subir a partir da quarta época "
    f"(sobreajuste), enquanto com o {NSR} ela se mantém estável. Na CNN própria, as três curvas praticamente se "
    "sobrepõem.")
figura(7, "Curvas de perda e acurácia (treino contínuo, validação tracejada)", "curvas_treino.png", 15.5)
titulo("5.4 Modelo final", 2)
conf = "; ".join(f"{a} → {b} ({n})" for n, a, b in R["confusoes"][:3])
par(f"O modelo de maior acurácia de validação foi a {final['tipo']} com {final['upscaling']} "
    f"({final['tamanho']} × {final['tamanho']} pixels), com {pct(final['acuracia_teste'])} no teste, acima da meta de "
    f"80 % do enunciado. A matriz de confusão normalizada (Figura 8) mostra que as confusões mais frequentes foram: "
    f"{conf}.")
figura(8, "Matriz de confusão normalizada do modelo final", "matriz_confusao.png", 12)
figura(9, "Exemplos de erros do modelo final", "erros.png", 14)
titulo("5.5 Inferência", 2)
par("As Figuras 10 e 11 mostram a inferência com a exibição exigida pelo enunciado: a imagem de entrada, a versão "
    "pré-processada de 32 × 32, a versão ampliada que entra na rede, as probabilidades das cinco classes mais "
    "prováveis e a acurácia do modelo no teste. A Figura 11 usa uma foto externa ao CIFAR-10, o gato Chelsea do "
    "scikit-image, com 300 × 451 pixels.")
figura(10, "Inferência em uma imagem do conjunto de teste", "inferencia_teste_0.png", 16)
figura(11, "Inferência em uma foto externa ao dataset", "inferencia_externa_gato.png", 16)
if (FIG / "inferencia_leopardo_160068.png").exists():
    par("A Figura 12 usa a imagem 160068 do BSD500, empregada no Projeto M2, que mostra um leopardo-nebuloso sobre "
        "um galho. O modelo respondeu avião com 91 % de probabilidade, um erro com alta confiança que reúne três "
        "causas: a classe leopardo não existe no CIFAR-10 (o classificador é de conjunto fechado e sempre escolhe uma "
        "das dez classes); a imagem é em tons de cinza, enquanto todo o treino é colorido; e o recorte quadrado "
        "central cortou a cabeça do animal, deixando sobretudo o galho horizontal e as manchas, uma silhueta "
        "alongada sobre fundo uniforme, parecida com a de aviões no céu. O caso também mostra que a probabilidade da "
        "softmax não é uma medida confiável de certeza fora da distribuição do treino.")
    figura(12, "Inferência na imagem 160068 do BSD500 (leopardo, classe fora do CIFAR-10)", "inferencia_leopardo_160068.png", 16)

# ------------------------------------------------------------ 6 discussão
titulo("6 ANÁLISE E DISCUSSÃO DOS RESULTADOS")
titulo("6.1 Por que o upscaling ajudou mais a rede pré-treinada", 2)
par("A MobileNetV2 reduz a resolução por um fator 32. Com entrada de 32 × 32, o último mapa de características tem "
    "1 × 1 pixel; com 96 × 96, tem 3 × 3. Além disso, os filtros aprendidos no ImageNet respondem a objetos com dezenas "
    "de pixels; em 32 × 32, um olho ou uma roda tem um ou dois pixels e não ativa esses filtros. O upscaling não cria "
    "informação nova, mas coloca o objeto numa escala compatível com o pré-treino e preserva posições espaciais até as "
    f"camadas profundas. Na CNN própria, treinada do zero, os filtros aprendem diretamente na escala de 32 × 32, e "
    f"o upscaling praticamente não teve efeito: {pp(cnnb, cnn32)} p.p. com bicúbica e {pp(cnns, cnn32)} p.p. com "
    f"{NSR}, variações da ordem do ruído entre execuções, com o dobro do tempo de treino. Como a imagem ampliada não "
    f"contém informação nova, uma rede que já se ajusta à resolução original não tem o que ganhar.")
titulo("6.2 Super-resolução × interpolação", 2)
dif_mn = (mns["acuracia_teste"] - mnb["acuracia_teste"]) * 100
dif_cnn = (cnns["acuracia_teste"] - cnnb["acuracia_teste"]) * 100
par(f"O {NSR} reconstrói melhor as bordas, como mostram o PSNR e o SSIM da Tabela 3, embora a margem sobre a melhor "
    f"interpolação seja pequena ({br(q[SR]['psnr'] - q['lanczos']['psnr'])} dB sobre Lanczos). Na classificação, o "
    f"efeito dependeu da rede. Na MobileNetV2, o {NSR} superou a bicúbica em {br(dif_mn)} p.p. "
    f"({pct(mns['acuracia_teste'])} contra {pct(mnb['acuracia_teste'])}), e foi essa diferença que levou o modelo "
    f"acima da meta de 80 %. Uma explicação plausível é que os filtros pré-treinados no ImageNet foram aprendidos em "
    f"fotografias nítidas: a imagem bicúbica de 96 × 96 parece uma foto desfocada, enquanto a super-resolução produz "
    f"bordas mais próximas das estatísticas do pré-treino. A Figura 7 reforça essa leitura, pois com a bicúbica a "
    f"rede sobreajusta mais cedo. Na CNN própria, a diferença foi de {br(dif_cnn)} p.p.: uma rede treinada do zero "
    f"aprende com as bordas suaves ou nítidas indistintamente. Como cada configuração foi treinada uma única vez, o "
    f"ganho da super-resolução na MobileNetV2 deveria ser confirmado com várias sementes, mas ele é bem maior do que "
    f"as variações observadas na CNN própria.")
titulo("6.3 Custo do upscaling", 2)
custo = mns["segundos_treino"] / mn32["segundos_treino"]
par(f"Ampliar três vezes multiplica o número de pixels por nove. Na MobileNetV2, o treino com 96 × 96 levou "
    f"{br(custo, 1)} vezes o tempo do treino com 32 × 32, e a inferência passou de {br(mn32['ms_inferencia'])} para "
    f"{br(mns['ms_inferencia'])} ms por imagem. Isso confirma o alerta do enunciado sobre ampliar demais e foi o motivo "
    f"de usar o menor fator com pesos ImageNet disponíveis. O upscaling em si foi barato: menos de 2 ms por imagem com a "
    f"super-resolução.")
titulo("6.4 Problemas encontrados", 2)
par("Quatro problemas merecem registro. O primeiro foi a falta de GPU no computador usado, contornada pelo recorte "
    "estratificado do treino e por menos épocas; o notebook detecta a GPU e usa o treino completo no Colab, o que deve "
    "aumentar todas as acurácias. O segundo foi a incompatibilidade da OpenCV 5.x com os modelos .pb do tutorial "
    "dnn_superres, resolvida fixando a série 4.x. O terceiro foram as confusões entre classes parecidas em baixa "
    "resolução (gato × cachorro, cervo × cavalo, caminhão × automóvel), em que a diferença está em detalhes finos que 32 × 32 pixels "
    "mal representam e que nenhum upscaling recupera. O quarto é a diferença de domínio na câmera: objetos reais "
    "aparecem com fundos, iluminação e enquadramento diferentes dos do CIFAR-10. Por isso o script recorta o quadrado "
    "central, mostra exatamente o que é classificado e aplica a mesma redução com anti-aliasing do treino; ainda assim, "
    "o objeto precisa ocupar a maior parte do quadro.")
titulo("6.5 Limitações", 2)
par("Cada configuração foi treinada uma única vez, com semente fixa; diferenças pequenas entre configurações exigiriam "
    "várias execuções para serem confirmadas. A comparação de qualidade do upscaling usou o protocolo de redução e "
    "reconstrução, já que o CIFAR-10 não tem versões de alta resolução. Por fim, o classificador é de conjunto fechado: "
    "qualquer imagem recebe uma das dez classes, mesmo que não pertença a nenhuma delas.")

# ------------------------------------------------------------ 7 conclusão
titulo("7 CONCLUSÃO")
par(f"Este trabalho implementou a cadeia pedida no enunciado: pré-processamento com OpenCV (anti-aliasing antes da "
    f"redução, CLAHE avaliado por validação e normalização com aumento de dados), comparação de seis técnicas de "
    f"upscaling e treino de duas CNNs sem e com upscaling, avaliadas no teste oficial do CIFAR-10. A super-resolução "
    f"{NSR} teve a melhor qualidade de reconstrução, e o upscaling elevou a acurácia da MobileNetV2 de "
    f"{pct(mn32['acuracia_teste'])} para {pct(mns['acuracia_teste'])}. O modelo final, {final['tipo']} com "
    f"{final['upscaling']}, alcançou {pct(final['acuracia_teste'])} no teste e foi usado na inferência de imagens "
    f"externas e pela câmera. O principal resultado é que o upscaling foi decisivo para a rede pré-treinada, que em "
    f"32 × 32 não passou de {pct(mn32['acuracia_teste'])}, e que nela a super-resolução rendeu "
    f"{br((mns['acuracia_teste'] - mnb['acuracia_teste']) * 100)} p.p. a mais que a interpolação bicúbica; já na CNN "
    f"treinada do zero, o upscaling não trouxe ganho e apenas dobrou o custo. Como trabalhos futuros, sugere-se "
    f"treinar com o conjunto completo em GPU, repetir os experimentos com várias sementes para medir a variação, "
    f"testar fatores intermediários de upscaling e ajustar o modelo com fotos reais da câmera para reduzir a diferença "
    f"de domínio.")

# ------------------------------------------------------------ referências
pagina()
par("REFERÊNCIAS", negrito=True, centro=True, depois=12)
refs = [
    ("DONG, C.; LOY, C. C.; TANG, X. Accelerating the super-resolution convolutional neural network. In: EUROPEAN "
     "CONFERENCE ON COMPUTER VISION, 14., 2016, Amsterdam. ", "Proceedings", " [...]. Cham: Springer, 2016. p. 391-407."),
    ("GONZALEZ, R. C.; WOODS, R. E. ", "Processamento digital de imagens", ". 3. ed. São Paulo: Pearson Prentice Hall, 2010."),
    ("GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. ", "Deep learning", ". Cambridge: MIT Press, 2016."),
    ("IOFFE, S.; SZEGEDY, C. Batch normalization: accelerating deep network training by reducing internal covariate "
     "shift. In: INTERNATIONAL CONFERENCE ON MACHINE LEARNING, 32., 2015, Lille. ", "Proceedings", " [...]. PMLR, 2015. p. 448-456."),
    ("KRIZHEVSKY, A. ", "Learning multiple layers of features from tiny images", ". Toronto: University of Toronto, 2009. Technical report."),
    ("KRIZHEVSKY, A.; SUTSKEVER, I.; HINTON, G. E. ImageNet classification with deep convolutional neural networks. ",
     "Advances in Neural Information Processing Systems", ", v. 25, p. 1097-1105, 2012."),
    ("OPENCV. ", "Upscaling images: single-output", ". OpenCV documentation, 2026. Disponível em: "
     "https://docs.opencv.org/4.x/d5/d29/tutorial_dnn_superres_upscale_image_single.html. Acesso em: 29 nov. 2026."),
    ("SANDLER, M. et al. MobileNetV2: inverted residuals and linear bottlenecks. In: IEEE CONFERENCE ON COMPUTER VISION "
     "AND PATTERN RECOGNITION, 2018, Salt Lake City. ", "Proceedings", " [...]. IEEE, 2018. p. 4510-4520."),
    ("SHI, W. et al. Real-time single image and video super-resolution using an efficient sub-pixel convolutional "
     "neural network. In: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2016, Las Vegas. ", "Proceedings",
     " [...]. IEEE, 2016. p. 1874-1883."),
    ("VIEL, F. ", "ColabProjects: IA e PDI", ". GitHub, 2026. Disponível em: https://github.com/VielF/ColabProjects. "
     "Acesso em: 29 nov. 2026."),
    ("WANG, Z. et al. Image quality assessment: from error visibility to structural similarity. ",
     "IEEE Transactions on Image Processing", ", v. 13, n. 4, p. 600-612, 2004."),
    ("ZUIDERVELD, K. Contrast limited adaptive histogram equalization. In: HECKBERT, P. S. (ed.). ", "Graphics gems IV",
     ". San Diego: Academic Press, 1994. p. 474-485."),
]
for antes, negrito_txt, depois in refs:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_after = Pt(12)
    p.add_run(antes)
    p.add_run(negrito_txt).bold = True
    p.add_run(depois)

doc.save(SAIDA)
print("ok", SAIDA)
