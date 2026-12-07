"""Gera Apresentacao_M3_Nilson_Andrey.pptx no mesmo visual da apresentacao da M2."""
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

import os
PASTA = Path(os.environ.get("M3_PASTA", r"C:\Users\nilson.hoffmann\TRUST_TECH\TrabalhoM3"))
FIG = PASTA / "figuras"
R = json.loads((FIG / "resumo_resultados.json").read_text(encoding="utf-8"))
SAIDA = PASTA / "Apresentacao_M3_Nilson_Andrey.pptx"

NAVY = RGBColor(0x1E, 0x1B, 0x2E)
ROXO = RGBColor(0x6B, 0x4C, 0x9A)
VERDE = RGBColor(0x2A, 0x9D, 0x8F)
CARD = RGBColor(0xF1, 0xEE, 0xF6)
CINZA = RGBColor(0x6E, 0x6A, 0x80)
BRANCO = RGBColor(0xFF, 0xFF, 0xFF)
TEXTO = RGBColor(0x22, 0x20, 0x30)
SERIF, SANS, MONO = "Cambria", "Calibri", "Consolas"
NOMES = {"nearest": "Vizinho", "bilinear": "Bilinear", "bicubic": "Bicúbica", "lanczos": "Lanczos",
         "espcn": "ESPCN", "fsrcnn": "FSRCNN"}


def br(x, c=2):
    return f"{x:,.{c}f}".replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "−")


def pct(x, c=1):
    return br(x * 100, c) + "%"


def res(tipo, metodo, escala):
    return next(r for r in R["resultados"] if r["tipo"] == tipo and r["metodo"] == metodo and r["escala"] == escala)


SR = R["metodo_sr"]
NSR = NOMES[SR]
q = R["qualidade_upscaling"]
cnn32, cnnb, cnns = res("CNN própria", None, 1), res("CNN própria", "bicubic", 2), res("CNN própria", SR, 2)
mn32, mnb, mns = res("MobileNetV2", None, 1), res("MobileNetV2", "bicubic", 3), res("MobileNetV2", SR, 3)
final = max(R["resultados"], key=lambda r: r["melhor_val"])

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
VAZIO = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height
numero = [0]


def caixa(slide, x, y, w, h, texto="", tam=16, cor=TEXTO, fonte=SANS, negrito=False, italico=False,
          alinhar=PP_ALIGN.LEFT, ancora=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = ancora
    tf.margin_left = tf.margin_right = Inches(0.05)
    linhas = texto if isinstance(texto, list) else [texto]
    for i, linha in enumerate(linhas):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = alinhar
        r = p.add_run()
        r.text = linha
        r.font.size, r.font.name, r.font.bold, r.font.italic = Pt(tam), fonte, negrito, italico
        r.font.color.rgb = cor
    return tb


def retangulo(slide, x, y, w, h, cor, arredondado=True):
    forma = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if arredondado else MSO_SHAPE.RECTANGLE, x, y, w, h)
    forma.fill.solid()
    forma.fill.fore_color.rgb = cor
    forma.line.fill.background()
    forma.shadow.inherit = False
    if arredondado:
        forma.adjustments[0] = 0.06
    return forma


def novo(titulo_txt):
    numero[0] += 1
    s = prs.slides.add_slide(VAZIO)
    caixa(s, Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.9), titulo_txt, 32, NAVY, SERIF, True)
    caixa(s, Inches(0.6), Inches(7.0), Inches(8), Inches(0.3), "Projeto M3 · Processamento de Imagens · UNIVALI", 10, CINZA)
    caixa(s, Inches(12.2), Inches(7.0), Inches(0.6), Inches(0.3), str(numero[0]), 10, CINZA, alinhar=PP_ALIGN.RIGHT)
    return s


def imagem(slide, arquivo, x, y, w=None, h=None):
    caminho = FIG / arquivo
    if w and h:   # encaixa mantendo a proporção
        lw, lh = Image.open(caminho).size
        escala = min(w / lw, h / lh)
        nw, nh = int(lw * escala), int(lh * escala)
        return slide.shapes.add_picture(str(caminho), x + (w - nw) // 2, y + (h - nh) // 2, nw, nh)
    return slide.shapes.add_picture(str(caminho), x, y, width=w, height=h)


def cartao(slide, x, y, w, h, titulo_txt, corpo, cor=VERDE, tam_corpo=15):
    retangulo(slide, x, y, w, h, CARD)
    caixa(slide, x + Inches(0.25), y + Inches(0.2), w - Inches(0.5), Inches(0.5), titulo_txt, 19, cor, SERIF, True)
    caixa(slide, x + Inches(0.25), y + Inches(0.75), w - Inches(0.5), h - Inches(0.9), corpo, tam_corpo, TEXTO)


def numero_grande(slide, x, y, w, valor, rotulo, cor=ROXO):
    retangulo(slide, x, y, w, Inches(1.55), CARD)
    caixa(slide, x, y + Inches(0.15), w, Inches(0.8), valor, 34, cor, SERIF, True, alinhar=PP_ALIGN.CENTER)
    caixa(slide, x + Inches(0.15), y + Inches(0.95), w - Inches(0.3), Inches(0.55), rotulo, 13, CINZA, alinhar=PP_ALIGN.CENTER)


def bloco_codigo(slide, x, y, w, h, codigo, tam=12):
    retangulo(slide, x, y, w, h, RGBColor(0xF4, 0xF3, 0xF7), arredondado=False)
    barra = retangulo(slide, x, y, Inches(0.06), h, ROXO, arredondado=False)
    caixa(slide, x + Inches(0.2), y + Inches(0.12), w - Inches(0.3), h - Inches(0.2), codigo.strip("\n").split("\n"), tam, TEXTO, MONO)


def tabela(slide, x, y, w, cabecalho, linhas, larguras, tam=14, destaque=None):
    alt = Inches(0.42)
    t = slide.shapes.add_table(len(linhas) + 1, len(cabecalho), x, y, w, alt * (len(linhas) + 1)).table
    for j, lw in enumerate(larguras):
        t.columns[j].width = Inches(lw)
    for i, linha in enumerate([cabecalho] + linhas):
        for j, valor in enumerate(linha):
            c = t.cell(i, j)
            c.text = str(valor)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            f = p.runs[0].font
            f.size, f.name = Pt(tam), SANS
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = ROXO
                f.bold, f.color.rgb = True, BRANCO
            else:
                c.fill.fore_color.rgb = CARD if i % 2 else BRANCO
                f.color.rgb = TEXTO
                if destaque is not None and i - 1 == destaque:
                    f.bold, f.color.rgb = True, VERDE
    return t


# ============================================================ 1 capa
numero[0] += 1
s = prs.slides.add_slide(VAZIO)
retangulo(s, 0, 0, W, H, NAVY, arredondado=False)
imagem(s, "upscaling_capa.png", Inches(7.15), 0, Inches(6.18), H)
caixa(s, Inches(0.6), Inches(0.75), Inches(6.4), Inches(0.4), "UNIVERSIDADE DO VALE DO ITAJAÍ · CIÊNCIA DA COMPUTAÇÃO", 12, RGBColor(0x9A, 0x96, 0xB0))
caixa(s, Inches(0.6), Inches(1.9), Inches(6.4), Inches(2.4), ["Classificação de imagens", "com CNN e upscaling"], 40, BRANCO, SERIF, True)
caixa(s, Inches(0.6), Inches(4.0), Inches(6.4), Inches(0.9), f"CIFAR-10 sem upscaling, com interpolação bicúbica e com super-resolução {NSR}", 18, RGBColor(0xC9, 0xC4, 0xE0), italico=True)
caixa(s, Inches(0.6), Inches(5.4), Inches(6.4), Inches(0.5), "Nilson  ·  Andrey", 22, BRANCO, negrito=True)
caixa(s, Inches(0.6), Inches(5.95), Inches(6.4), Inches(0.4), "Prof. Felipe Viel  ·  Processamento de Imagens  ·  Projeto M3  ·  2026", 14, RGBColor(0xC9, 0xC4, 0xE0))

# ============================================================ 2 roteiro
s = novo("O que fizemos, na ordem em que vamos apresentar")
etapas = [("CIFAR-10", "32 × 32, 10 classes"), ("Pré-processo", "anti-aliasing e CLAHE"),
          ("Upscaling", "6 métodos, PSNR/SSIM"), ("Duas CNNs", "própria e MobileNetV2"),
          ("Sem × com", "acurácia no teste"), ("Inferência", "qualquer imagem e câmera")]
largura, passo = Inches(1.78), Inches(2.06)
for i, (nome, sub) in enumerate(etapas):
    x = Inches(0.6) + passo * i
    cor = ROXO if i < 3 else VERDE
    retangulo(s, x, Inches(2.4), largura, Inches(2.2), CARD)
    circulo = s.shapes.add_shape(MSO_SHAPE.OVAL, x + Inches(0.2), Inches(2.6), Inches(0.55), Inches(0.55))
    circulo.fill.solid(); circulo.fill.fore_color.rgb = cor; circulo.line.fill.background()
    caixa(s, x + Inches(0.2), Inches(2.6), Inches(0.55), Inches(0.55), str(i + 1), 16, BRANCO, negrito=True, alinhar=PP_ALIGN.CENTER, ancora=MSO_ANCHOR.MIDDLE)
    caixa(s, x + Inches(0.1), Inches(3.3), largura - Inches(0.2), Inches(0.6), nome, 15, NAVY, negrito=True)
    caixa(s, x + Inches(0.1), Inches(3.9), largura - Inches(0.2), Inches(0.7), sub, 13, CINZA)
    if i < len(etapas) - 1:
        seta = s.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, x + largura + Inches(0.06), Inches(3.4), Inches(0.16), Inches(0.2))
        seta.rotation = 90; seta.fill.solid(); seta.fill.fore_color.rgb = cor; seta.line.fill.background()
caixa(s, Inches(0.6), Inches(5.2), Inches(12), Inches(1.2),
      "Pergunta do projeto: aumentar o tamanho das imagens antes da rede facilita o treino e o reconhecimento?",
      20, ROXO, SERIF, True)

# ============================================================ 3 problema
s = novo("O problema: imagens de 32 × 32 pixels")
imagem(s, "amostras_cifar10.png", Inches(0.5), Inches(1.3), Inches(5.6), Inches(5.6))
cartao(s, Inches(6.5), Inches(1.4), Inches(6.2), Inches(1.65), "Detalhe de 1 ou 2 pixels",
       "Olhos, rodas e patas quase desaparecem: até uma pessoa erra várias dessas imagens.")
cartao(s, Inches(6.5), Inches(3.25), Inches(6.2), Inches(1.65), "Rede pré-treinada perde o espaço",
       "A MobileNetV2 reduz a resolução 32 vezes: 32 × 32 vira um mapa de 1 × 1; 96 × 96 vira 3 × 3.", ROXO)
cartao(s, Inches(6.5), Inches(5.1), Inches(6.2), Inches(1.65), "Por que o CIFAR-10",
       "Fotos naturais (como as do treino do ESPCN) e objetos que dá para mostrar na câmera.")

# ============================================================ 4 dataset
s = novo("Dataset e divisão treino / validação / teste")
n_tr, n_va, n_te = R["n_treino"], R["n_val"], R["n_teste"]
numero_grande(s, Inches(0.6), Inches(1.6), Inches(2.85), br(n_tr, 0), "imagens de treino")
numero_grande(s, Inches(3.65), Inches(1.6), Inches(2.85), br(n_va, 0), "validação (10% do treino)")
numero_grande(s, Inches(6.7), Inches(1.6), Inches(2.85), br(n_te, 0), "teste oficial completo", VERDE)
numero_grande(s, Inches(9.75), Inches(1.6), Inches(2.95), "10", "classes balanceadas", VERDE)
texto_recorte = ("Treino completo (50.000 imagens) na GPU do Colab." if R["modo_completo"] else
                 f"Sem GPU: recorte estratificado de {br(n_tr + n_va, 0)} imagens do treino "
                 f"({br((n_tr + n_va) / 10, 0)} por classe), como o "
                 f"enunciado permite. O notebook detecta a GPU e usa as 50.000 no Colab.")
cartao(s, Inches(0.6), Inches(3.55), Inches(6), Inches(2.9), "Divisão",
       ["O CIFAR-10 já vem separado: 50.000 de treino e 10.000 de teste. Mantivemos essa divisão.", "", texto_recorte])
cartao(s, Inches(6.8), Inches(3.55), Inches(5.9), Inches(2.9), "Regra que seguimos",
       ["Toda escolha (CLAHE, método de upscaling, modelo final) foi feita na validação.", "",
        "O teste só foi usado para medir a acurácia final."], ROXO)

# ============================================================ 5 anti-aliasing
s = novo("Pré-processamento 1: anti-aliasing antes de reduzir")
imagem(s, "antialiasing.png", Inches(0.5), Inches(1.3), Inches(12.3), Inches(3.4))
bloco_codigo(s, Inches(0.6), Inches(4.85), Inches(7.1), Inches(1.9), '''
fator = quadrado.shape[0] / 32
sigma = 0.5 * fator                    # passa-baixa
quadrado = cv2.GaussianBlur(quadrado, (0, 0), sigma)
cv2.resize(quadrado, (32, 32), interpolation=cv2.INTER_AREA)''', 13)
cartao(s, Inches(7.95), Inches(4.85), Inches(4.75), Inches(1.9), "Por que",
       "Fotos e câmera têm centenas de pixels. Reduzir sem filtro gera serrilhado (aliasing) e a imagem deixa de parecer com o CIFAR-10.", tam_corpo=13)

# ============================================================ 6 CLAHE
s = novo("Pré-processamento 2: CLAHE, testado na validação")
imagem(s, "clahe_amostras.png", Inches(0.5), Inches(1.3), Inches(7.6), Inches(3.4))
numero_grande(s, Inches(8.5), Inches(1.5), Inches(2.0), pct(R["val_sem_clahe"]), "validação sem CLAHE")
numero_grande(s, Inches(10.7), Inches(1.5), Inches(2.0), pct(R["val_com_clahe"]), "validação com CLAHE", VERDE)
decisao = "Entrou na cadeia final" if R["usar_clahe"] else "Ficou fora da cadeia final"
cartao(s, Inches(8.5), Inches(3.3), Inches(4.2), Inches(1.6), decisao,
       "Só entraria se não piorasse a validação.", ROXO, 14)
cartao(s, Inches(0.6), Inches(5.0), Inches(12.1), Inches(1.75), "Pré-processamento 3: normalização e aumento de dados (dentro do modelo)",
       "Rescaling para [0, 1] (CNN) ou [-1, 1] (MobileNetV2) + espelhamento horizontal e translação de 10% no treino. "
       "O modelo salvo recebe a imagem em [0, 255]: a câmera não precisa repetir esses passos.", tam_corpo=14)

# ============================================================ 7 upscaling
s = novo("Upscaling: interpolação × super-resolução da OpenCV")
imagem(s, "upscaling_visual.png", Inches(0.4), Inches(1.25), Inches(12.5), Inches(2.6))
bloco_codigo(s, Inches(0.6), Inches(4.1), Inches(6.6), Inches(2.6), f'''
sr = cv2.dnn_superres.DnnSuperResImpl_create()
sr.readModel("modelos_sr/{SR.upper()}_x3.pb")
sr.setModel("{SR}", 3)
ampliada = sr.upsample(img_bgr)       # 32 -> 96

cv2.resize(img, None, fx=3, fy=3,
           interpolation=cv2.INTER_CUBIC)   # bicúbica''', 13)
cartao(s, Inches(7.45), Inches(4.1), Inches(5.25), Inches(2.6), "ESPCN e FSRCNN",
       "Redes pequenas treinadas para reconstruir bordas. O ESPCN trabalha no tamanho pequeno e só no fim "
       "reorganiza canais em pixels (sub-pixel): rápido.", ROXO, 14)

# ============================================================ 8 qualidade
s = novo("Qualidade do upscaling (16 → 32 pixels)")
ordem = ["nearest", "bilinear", "bicubic", "lanczos", "fsrcnn", "espcn"]
idx_sr = ordem.index(SR)
tabela(s, Inches(0.6), Inches(1.5), Inches(6.0), ["Método", "PSNR (dB)", "SSIM", "ms/img"],
       [[NOMES[m], br(q[m]["psnr"]), br(q[m]["ssim"], 3), br(q[m]["ms"], 2)] for m in ordem], [1.8, 1.5, 1.3, 1.4], 15, idx_sr)
imagem(s, "qualidade_upscaling.png", Inches(6.9), Inches(1.5), Inches(5.9), Inches(2.6))
cartao(s, Inches(6.9), Inches(4.4), Inches(5.8), Inches(2.3), f"{NSR} escolhido",
       f"Maior PSNR: {br(q[SR]['psnr'])} dB contra {br(q['bicubic']['psnr'])} dB da bicúbica. "
       f"Menos de 2 ms por imagem: ampliar o dataset todo leva segundos.", VERDE, 14)

# ============================================================ 9 modelos
s = novo("As duas redes treinadas")
cartao(s, Inches(0.6), Inches(1.4), Inches(6.0), Inches(2.4), "CNN própria (do zero)",
       ["Base: prática CNN do professor (Conv + MaxPool, Dense, Dropout 0,3).",
        "+ BatchNorm e Global Average Pooling: mesma rede em 32 e 64 px.",
        f"Entradas: 32 px (sem) e 64 px (bicúbica e {NSR} × 2)."], VERDE, 14)
cartao(s, Inches(6.75), Inches(1.4), Inches(5.95), Inches(2.4), "MobileNetV2 pré-treinada",
       ["Pesos do ImageNet (224 px), permitida pelo enunciado.",
        "Fase 1: só a cabeça nova. Fase 2: rede inteira com lr 10× menor.",
        f"Entradas: 32 px (sem) e 96 px (bicúbica e {NSR} × 3)."], ROXO, 14)
bloco_codigo(s, Inches(0.6), Inches(4.05), Inches(12.1), Inches(2.65), '''
base = keras.applications.MobileNetV2(input_shape=(96, 96, 3), include_top=False, weights="imagenet")
x = camadas_aumento()(entrada)                 # RandomFlip + RandomTranslation
x = layers.Rescaling(1 / 127.5, offset=-1)(x)  # [-1, 1] do pré-treino
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
saida = layers.Dense(10, activation="softmax")(layers.Dropout(0.2)(x))''', 13)

# ============================================================ 10 resultados
s = novo("Resultado: acurácia no teste sem × com upscaling")
imagem(s, "comparacao_acuracia.png", Inches(0.4), Inches(1.25), Inches(8.1), Inches(4.5))
ganho_mn = (mns["acuracia_teste"] - mn32["acuracia_teste"]) * 100
ganho_cnn = (max(cnns["acuracia_teste"], cnnb["acuracia_teste"]) - cnn32["acuracia_teste"]) * 100
numero_grande(s, Inches(8.8), Inches(1.4), Inches(3.9), f"{'+' if ganho_mn >= 0 else ''}{br(ganho_mn, 1)} p.p.",
              f"MobileNetV2: {pct(mn32['acuracia_teste'])} → {pct(mns['acuracia_teste'])} ({NSR} × 3)", VERDE)
numero_grande(s, Inches(8.8), Inches(3.15), Inches(3.9), f"{'+' if ganho_cnn >= 0 else ''}{br(ganho_cnn, 1)} p.p.",
              f"CNN própria: {pct(cnn32['acuracia_teste'])} → melhor com upscaling")
numero_grande(s, Inches(8.8), Inches(4.9), Inches(3.9), pct(final["acuracia_teste"]),
              f"modelo final: {final['tipo']} + {final['upscaling']}", ROXO)
caixa(s, Inches(0.6), Inches(6.0), Inches(8), Inches(0.8),
      f"Teste oficial completo: {br(R['n_teste'], 0)} imagens. Linha vermelha: meta de 80% do enunciado.", 13, CINZA)

# ============================================================ 11 curvas
s = novo("Curvas de treino")
imagem(s, "curvas_treino.png", Inches(0.5), Inches(1.2), Inches(8.6), Inches(5.6))
cartao(s, Inches(9.35), Inches(1.4), Inches(3.35), Inches(2.5), "MobileNetV2 32 px",
       "Fica abaixo desde a 1ª época: o limite é a resolução, não o número de épocas.", ROXO, 14)
cartao(s, Inches(9.35), Inches(4.1), Inches(3.35), Inches(2.5), "Parada antecipada",
       "Pesos da melhor época na validação (paciência 4).", VERDE, 14)

# ============================================================ 12 modelo final
s = novo("Modelo final: onde ele erra")
imagem(s, "matriz_confusao.png", Inches(0.5), Inches(1.2), Inches(6.0), Inches(5.7))
linhas_conf = [f"{a} → {b}: {n} imagens" for n, a, b in R["confusoes"][:4]]
cartao(s, Inches(6.8), Inches(1.4), Inches(5.9), Inches(2.6), "Confusões mais frequentes", linhas_conf, ROXO, 15)
imagem(s, "erros.png", Inches(6.8), Inches(4.2), Inches(5.9), Inches(2.6))

# ============================================================ 13 inferência
s = novo("Inferência: imagem exibida + score + acurácia do modelo")
imagem(s, "inferencia_externa_gato.png", Inches(0.4), Inches(1.25), Inches(12.5), Inches(3.3))
imagem(s, "inferencia_teste_0.png", Inches(0.4), Inches(4.55), Inches(8.3), Inches(2.3))
cartao(s, Inches(8.9), Inches(4.65), Inches(3.8), Inches(2.1), "Qualquer imagem",
       "Mesma cadeia do treino: recorte, anti-aliasing, 32 × 32, upscaling, CNN.", VERDE, 14)

# ============================================================ 14 câmera
s = novo("Extra: classificação pela câmera (inferência em CPU)")
etapas_cam = ["Quadro da câmera", "Recorte quadrado central", "Gaussiano + INTER_AREA → 32 × 32",
              f"{NOMES.get(final['metodo'] or 'bicubic', 'Bicúbica')} → {final['tamanho']} px", "Modelo salvo → top-3"]
for i, nome in enumerate(etapas_cam):
    x = Inches(0.6) + Inches(2.45) * i
    retangulo(s, x, Inches(1.5), Inches(2.2), Inches(1.3), CARD)
    caixa(s, x + Inches(0.1), Inches(1.5), Inches(2.0), Inches(1.3), nome, 15, NAVY, negrito=True,
          alinhar=PP_ALIGN.CENTER, ancora=MSO_ANCHOR.MIDDLE)
bloco_codigo(s, Inches(0.6), Inches(3.2), Inches(6.4), Inches(2.0), '''
python webcam_cifar10.py              # câmera
python webcam_cifar10.py --imagem x.jpg
# ESPAÇO classifica | C contínuo | S salva | ESC''', 14)
cartao(s, Inches(7.25), Inches(3.2), Inches(5.45), Inches(3.5), "Como usar na apresentação",
       ["O modelo e o config.json saem da seção 8 do notebook.",
        "O quadrado verde mostra o que é classificado: o objeto deve ocupar quase todo o quadro.",
        "Objetos: carrinho, foto de cachorro, gato, avião ou navio no celular."], ROXO, 14)

# ============================================================ 15 discussão
s = novo("Análise e problemas encontrados")
cartao(s, Inches(0.6), Inches(1.4), Inches(6.0), Inches(2.6), "Upscaling ajudou mais a pré-treinada",
       "Coloca o objeto na escala do ImageNet e mantém mapa 3 × 3 no fim. A CNN do zero já se adapta a 32 px.", VERDE, 14)
dif = (mns["acuracia_teste"] - mnb["acuracia_teste"]) * 100
cartao(s, Inches(6.75), Inches(1.4), Inches(5.95), Inches(2.6), f"{NSR} × bicúbica",
       f"+{br(dif, 1)} p.p. na MobileNetV2: bordas nítidas, como nas fotos do ImageNet; com a bicúbica ela sobreajusta antes. "
       f"Na CNN do zero: {br((cnns['acuracia_teste'] - cnnb['acuracia_teste']) * 100, 1).replace('-', '−')} p.p.", ROXO, 14)
cartao(s, Inches(0.6), Inches(4.2), Inches(6.0), Inches(2.5), "Custo",
       f"96 px = 9× pixels: treino {br(mns['segundos_treino'] / mn32['segundos_treino'], 1)}× mais longo. Por isso o menor fator com pesos ImageNet.", ROXO, 14)
cartao(s, Inches(6.75), Inches(4.2), Inches(5.95), Inches(2.5), "Problemas",
       ["Sem GPU local: recorte do treino.", "OpenCV 5 não lê os .pb: fixamos a 4.x.",
        "Câmera: fundo e enquadramento diferentes do CIFAR-10."], VERDE, 14)

# ============================================================ 16 conclusão
s = novo("Conclusão")
for i, (titulo_txt, corpo, cor) in enumerate([
        ("Pré-processamento", "Anti-aliasing leva qualquer imagem ao domínio do CIFAR-10; CLAHE decidido pela validação.", VERDE),
        ("Upscaling", f"Decisivo na pré-treinada ({pct(mn32['acuracia_teste'])} → {pct(mns['acuracia_teste'])}), "
                      f"com {NSR} acima da bicúbica. Sem ganho na CNN do zero.", ROXO),
        ("Resultado", f"{final['tipo']} + {final['upscaling']}: {pct(final['acuracia_teste'])} no teste (meta: 80%).", VERDE)]):
    cartao(s, Inches(0.6) + Inches(4.1) * i, Inches(1.5), Inches(3.9), Inches(3.0), titulo_txt, corpo, cor, 16)
caixa(s, Inches(0.6), Inches(5.0), Inches(12.1), Inches(1.5),
      "Próximos passos: treino completo em GPU, várias sementes para medir a variação e ajuste com fotos reais da câmera.",
      18, NAVY, SERIF, True)

prs.save(SAIDA)
print("ok", SAIDA, numero[0], "slides")
