"""Gera Trabalho_M3_Nilson_Andrey.ipynb (celulas em markdown e codigo)."""
import nbformat as nbf
from pathlib import Path

SAIDA = Path(r"C:\Users\nilson.hoffmann\TRUST_TECH\TrabalhoM3\Trabalho_M3_Nilson_Andrey.ipynb")
celulas = []


def md(texto):
    celulas.append(nbf.v4.new_markdown_cell(texto.strip("\n")))


def code(texto):
    celulas.append(nbf.v4.new_code_cell(texto.strip("\n")))


# ---------------------------------------------------------------- capa
md(r"""
# Projeto M3 - Classificação de imagens com CNN e upscaling

**Disciplina:** Processamento de Imagens - Ciência da Computação / UNIVALI
**Professor:** Felipe Viel
**Integrantes:** *Nilson e Andrey*

**Problema.** Classificar as 10 classes do **CIFAR-10** (Opção 1 do enunciado) com uma rede neural convolucional e verificar se o **upscaling** das imagens de 32 × 32 pixels facilita o treinamento e o reconhecimento. O mesmo modelo é treinado **sem upscaling** (32 × 32) e **com upscaling** (interpolação bicúbica e super-resolução ESPCN da OpenCV), e as acurácias de teste são comparadas.

**Etapas do enunciado e onde estão neste notebook**

| Etapa | Seção |
|---|---|
| 1. Filtros e pré-processamentos (OpenCV), com justificativa | 3 |
| 2. CNN para classificar o dataset escolhido (CIFAR-10) | 5 |
| 3. Técnica de upscaling e comparação sem/com upscaling | 4 e 6 |
| 4. Divisão treino/teste (o CIFAR-10 já vem separado: 50.000/10.000) | 2 |
| 5. Acurácia no teste | 6 |
| Exibir a imagem da inferência e o score | 7 |
| Extra: câmera | `webcam_cifar10.py` (usa o modelo salvo na seção 8) |

**Como executar.** No Google Colab, ative a GPU (*Ambiente de execução → Alterar tipo → GPU*) e rode tudo: o notebook usa o conjunto de treino completo. Sem GPU (execução local em CPU), ele usa automaticamente um recorte estratificado do treino, como o enunciado permite. Os modelos de super-resolução são baixados para `modelos_sr/` na primeira execução.

**Referências de código.** A estrutura da CNN, a divisão em validação, as curvas de treino e a matriz de confusão seguem as práticas de CNN do professor (`IA/Exemplo_CNN.ipynb` e `IA/Resposta/Prática_CNN_correct.ipynb` em [VielF/ColabProjects](https://github.com/VielF/ColabProjects)). O upscaling segue o tutorial da OpenCV indicado no enunciado (*Super Resolution, dnn_superres*). Cada função traz em comentário a referência de origem.
""")

# ---------------------------------------------------------------- 1
md(r"""
## 1. Bibliotecas e configuração

A configuração detecta se há GPU. Com GPU (Colab) o treino usa as 50.000 imagens; sem GPU usa um recorte estratificado por classe, para o treino em CPU caber no tempo disponível. O conjunto de **teste é sempre o oficial completo (10.000 imagens)**, então as acurácias das duas execuções são comparáveis.
""")
code(r"""
import os
import sys
import time
import json
import itertools
import urllib.request
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
EM_COLAB = "google.colab" in sys.modules

import cv2
if not hasattr(cv2, "dnn_superres") or int(cv2.__version__.split(".")[0]) >= 5:
    # A super-resolução da OpenCV (dnn_superres) fica no pacote contrib. A série 5.x trocou o
    # importador de modelos TensorFlow (.pb) pelo de ONNX e não lê os modelos do tutorial: usamos a 4.x.
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "opencv-contrib-python<5"], check=True)
    raise SystemExit("opencv-contrib-python instalado. Reinicie o ambiente de execução e rode o notebook de novo.")

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import layers, models, callbacks
from sklearn.metrics import confusion_matrix, classification_report
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage import data as skdata

SEMENTE = 42
keras.utils.set_random_seed(SEMENTE)

PASTA = Path.cwd()
PASTA_SR = PASTA / "modelos_sr"
PASTA_MODELO = PASTA / "modelo_m3"
PASTA_FIG = PASTA / "figuras"
PASTA_IMAGENS = PASTA / "imagens_teste"
for pasta in (PASTA_SR, PASTA_MODELO, PASTA_FIG, PASTA_IMAGENS):
    pasta.mkdir(exist_ok=True)

GPU = tf.config.list_physical_devices("GPU")
MODO_COMPLETO = len(GPU) > 0

if MODO_COMPLETO:
    N_TREINO_POR_CLASSE = 5000     # treino completo (50.000 imagens)
    EPOCAS_CNN = 30
    EPOCAS_TESTE_CLAHE = 10
    EPOCAS_PRE_CABECA = 2
    EPOCAS_PRE_AJUSTE = 10
else:
    N_TREINO_POR_CLASSE = 1000     # recorte estratificado para CPU (10.000 imagens)
    EPOCAS_CNN = 12
    EPOCAS_TESTE_CLAHE = 5
    EPOCAS_PRE_CABECA = 2
    EPOCAS_PRE_AJUSTE = 4
N_TESTE = None                     # None = teste oficial completo (10.000 imagens)
if os.environ.get("M3_TESTE_RAPIDO"):
    # Só para verificar o código de ponta a ponta em poucos minutos (não usado nos resultados).
    N_TREINO_POR_CLASSE, EPOCAS_CNN, EPOCAS_TESTE_CLAHE, EPOCAS_PRE_CABECA, EPOCAS_PRE_AJUSTE, N_TESTE = 30, 1, 1, 1, 1, 300
FRACAO_VALIDACAO = 0.1
TAMANHO_LOTE = 64

print("Python", sys.version.split()[0], "| TensorFlow", tf.__version__, "| Keras", keras.__version__, "| OpenCV", cv2.__version__)
print("GPU:", GPU if GPU else "nenhuma (CPU)")
print("Modo:", "completo" if MODO_COMPLETO else "recorte para CPU", f"| {N_TREINO_POR_CLASSE} imagens de treino por classe")


def salvar_figura(nome):
    # Salva a figura atual em figuras/ (usadas no relatório e nos slides).
    plt.savefig(PASTA_FIG / f"{nome}.png", dpi=150, bbox_inches="tight")
""")

# ---------------------------------------------------------------- 2
md(r"""
## 2. Dataset CIFAR-10

O CIFAR-10 (KRIZHEVSKY, 2009) tem 60.000 imagens coloridas de 32 × 32 pixels em 10 classes balanceadas. Ele já vem separado em 50.000 imagens de treino e 10.000 de teste, então essa separação oficial foi mantida (item 4 do enunciado). Do treino, 10% são reservados para validação, como na prática do professor, e o teste só é usado na avaliação final.

O tamanho de 32 × 32 é justamente o problema tratado no projeto: com tão poucos pixels, bordas e texturas ficam com 1 ou 2 pixels de largura, e redes pré-treinadas em ImageNet (224 × 224) perdem quase toda a resolução espacial nas primeiras camadas.
""")
code(r"""
# Referência: carregamento e visualização de 'IA/Exemplo_CNN.ipynb' (datasets.cifar10.load_data).
import pickle

PASTA_CIFAR_LOCAL = Path.home() / ".keras" / "datasets" / "cifar-10-batches-py-target" / "cifar-10-batches-py"


def ler_lote_cifar(caminho):
    # Lote no formato original do CIFAR-10 (pickle com 'data' N x 3072 em ordem canal-linha-coluna e 'labels').
    # pickle é o formato oficial do dataset (o próprio Keras o lê assim); só lemos arquivos do cache local do Keras.
    with open(caminho, "rb") as arquivo:
        lote = pickle.load(arquivo, encoding="bytes")
    dados = lote.get(b"data", lote.get("data"))
    rotulos = lote.get(b"labels", lote.get("labels"))
    return np.asarray(dados, np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.asarray(rotulos)


def carregar_cifar10():
    # Usa os lotes já extraídos no cache do Keras, se existirem; senão, baixa pelo Keras (caso do Colab).
    if (PASTA_CIFAR_LOCAL / "test_batch").exists():
        partes = [ler_lote_cifar(PASTA_CIFAR_LOCAL / f"data_batch_{i}") for i in range(1, 6)]
        x_tr = np.concatenate([p[0] for p in partes]); y_tr = np.concatenate([p[1] for p in partes])
        return (x_tr, y_tr), ler_lote_cifar(PASTA_CIFAR_LOCAL / "test_batch")
    return keras.datasets.cifar10.load_data()


(x_treino_total, y_treino_total), (x_teste, y_teste) = carregar_cifar10()
y_treino_total = y_treino_total.ravel()
y_teste = y_teste.ravel()
if N_TESTE:
    x_teste, y_teste = x_teste[:N_TESTE], y_teste[:N_TESTE]
CLASSES =["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CLASSES_PT = ["avião", "automóvel", "pássaro", "gato", "cervo", "cachorro", "sapo", "cavalo", "navio", "caminhão"]

print("Treino oficial:", x_treino_total.shape, "| Teste oficial:", x_teste.shape, "| tipo:", x_teste.dtype)

plt.figure(figsize=(10, 10))
for i in range(25):
    plt.subplot(5, 5, i + 1)
    plt.xticks([]); plt.yticks([]); plt.grid(False)
    plt.imshow(x_treino_total[i])
    plt.xlabel(CLASSES_PT[y_treino_total[i]])
plt.suptitle("Amostras do treino do CIFAR-10 (32 × 32 pixels)")
salvar_figura("amostras_cifar10")
plt.show()
""")
code(r"""
def recorte_estratificado(y, n_por_classe, semente=SEMENTE):
    # Seleciona n_por_classe índices de cada classe, mantendo o balanceamento.
    gerador = np.random.default_rng(semente)
    indices = []
    for classe in range(len(CLASSES)):
        da_classe = np.flatnonzero(y == classe)
        indices.append(gerador.choice(da_classe, size=min(n_por_classe, len(da_classe)), replace=False))
    indices = np.concatenate(indices)
    gerador.shuffle(indices)
    return indices


# Referência: separação em validação da 'Prática_CNN_correct.ipynb' (índices embaralhados, val_ratio).
indices = recorte_estratificado(y_treino_total, N_TREINO_POR_CLASSE)
n_val = int(len(indices) * FRACAO_VALIDACAO)
x_val, y_val = x_treino_total[indices[:n_val]], y_treino_total[indices[:n_val]]
x_treino, y_treino = x_treino_total[indices[n_val:]], y_treino_total[indices[n_val:]]

print(f"Treino: {x_treino.shape} | Validação: {x_val.shape} | Teste: {x_teste.shape}")
contagem = np.bincount(y_treino, minlength=10)
print("Imagens de treino por classe:", dict(zip(CLASSES_PT, contagem.tolist())))
""")

# ---------------------------------------------------------------- 3
md(r"""
## 3. Pré-processamento

O enunciado pede ao menos um filtro ou pré-processamento da OpenCV, com justificativa. Foram usados três, cada um com um papel diferente:

1. **Suavização Gaussiana antes da redução + `cv2.resize` com `INTER_AREA` (anti-aliasing).** Na apresentação, a inferência pode ser testada com *qualquer imagem* e com a câmera, que têm centenas de pixels de lado. Antes de entrar na rede, elas precisam ser reduzidas para 32 × 32, como as do CIFAR-10. Reduzir sem filtrar causa **aliasing**: frequências acima do limite de Nyquist da nova grade viram padrões falsos (serrilhado, moiré), e a imagem deixa de parecer com as do treino. O filtro Gaussiano é um passa-baixa, o mesmo princípio da filtragem na frequência da M2, e o `INTER_AREA` faz a média dos pixels de cada bloco. O desvio-padrão segue a regra prática σ ≈ 0,5 × fator de redução. Essa mesma redução também é usada na seção 4 para medir a qualidade dos métodos de upscaling.
2. **CLAHE no canal L do espaço Lab (equalização adaptativa de histograma).** Fotos de câmera variam muito de iluminação. O CLAHE equaliza o contraste localmente sem alterar as cores (só a luminância L é modificada) e limita a amplificação de ruído pelo `clipLimit`. Como ele também altera as imagens de treino, sua utilidade é **testada** (seção 3.2): ele só entra na cadeia final se não piorar a acurácia de validação.
3. **Normalização e aumento de dados.** Os pixels são reescalados dentro do próprio modelo (camada `Rescaling`: [0, 1] na CNN própria e [-1, 1] na MobileNetV2, a faixa usada no seu pré-treino). Durante o treino, espelhamento horizontal e translações de até 10% (`RandomFlip`, `RandomTranslation`) geram variações das imagens e reduzem o sobreajuste. Com isso, o modelo salvo recebe a imagem em [0, 255] sem passo extra, o que simplifica a inferência pela câmera.
""")
code(r"""
def recorte_quadrado_central(img):
    # O CIFAR-10 tem imagens quadradas: recorta o maior quadrado central.
    altura, largura = img.shape[:2]
    lado = min(altura, largura)
    y0, x0 = (altura - lado) // 2, (largura - lado) // 2
    return img[y0:y0 + lado, x0:x0 + lado]


def reduzir_para_cifar(img_rgb, lado=32, suavizar=True):
    # Suavização Gaussiana (anti-aliasing) + INTER_AREA para levar qualquer imagem a 32 x 32.
    # sigma = 0,5 x fator de redução (regra prática de passa-baixa antes da subamostragem; GONZALEZ; WOODS, 2010).
    quadrado = recorte_quadrado_central(img_rgb)
    fator = quadrado.shape[0] / lado
    if suavizar and fator > 2:
        sigma = 0.5 * fator
        quadrado = cv2.GaussianBlur(quadrado, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return cv2.resize(quadrado, (lado, lado), interpolation=cv2.INTER_AREA)


def aplicar_clahe(img_rgb, limite=2.0, grade=4):
    # CLAHE apenas na luminância (canal L do Lab), preservando as cores.
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=limite, tileGridSize=(grade, grade)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def aplicar_clahe_lote(X):
    return np.stack([aplicar_clahe(img) for img in X])
""")
md(r"""
### 3.1. Efeito do anti-aliasing na redução para 32 × 32

Uma foto externa (o gato *Chelsea*, do scikit-image) é reduzida para 32 × 32 de três formas. A redução por vizinho mais próximo, sem filtro, pega um pixel a cada bloco e produz serrilhado. A suavização Gaussiana seguida de `INTER_AREA` gera uma imagem mais parecida com as do CIFAR-10. O PSNR é calculado contra uma referência de alta qualidade, a média por área de uma versão 8 vezes maior.
""")
code(r"""
gato = skdata.chelsea()          # foto externa ao CIFAR-10 (scikit-image), 300 x 451
quadrado = recorte_quadrado_central(gato)
referencia = cv2.resize(cv2.resize(quadrado, (256, 256), interpolation=cv2.INTER_AREA), (32, 32), interpolation=cv2.INTER_AREA)
sem_filtro = cv2.resize(quadrado, (32, 32), interpolation=cv2.INTER_NEAREST)
so_area = reduzir_para_cifar(gato, suavizar=False)
com_filtro = reduzir_para_cifar(gato, suavizar=True)

fig, ax = plt.subplots(1, 4, figsize=(15, 4))
ax[0].imshow(quadrado); ax[0].set_title(f"Original {quadrado.shape[1]} × {quadrado.shape[0]}")
for eixo, img, titulo in [(ax[1], sem_filtro, "Vizinho mais próximo (sem filtro)"),
                          (ax[2], so_area, "INTER_AREA"),
                          (ax[3], com_filtro, "Gaussiano + INTER_AREA")]:
    psnr = peak_signal_noise_ratio(referencia, img, data_range=255)
    eixo.imshow(img, interpolation="nearest"); eixo.set_title(f"{titulo}\nPSNR {psnr:.2f} dB")
for eixo in ax: eixo.axis("off")
plt.suptitle("Redução de uma foto externa para 32 × 32")
salvar_figura("antialiasing")
plt.show()
""")
md(r"""
### 3.2. Teste do CLAHE

Para decidir se o CLAHE entra na cadeia, a mesma CNN da seção 5 é treinada em 32 × 32 com e sem CLAHE, com poucas épocas, e as acurácias de **validação** são comparadas. O teste não é usado nessa decisão, para não contaminar a avaliação final.
""")
code(r"""
amostras = [x_treino[i] for i in range(6)]
fig, ax = plt.subplots(2, 6, figsize=(14, 5))
for j, img in enumerate(amostras):
    ax[0, j].imshow(img, interpolation="nearest"); ax[0, j].set_title(CLASSES_PT[y_treino[j]]); ax[0, j].axis("off")
    ax[1, j].imshow(aplicar_clahe(img), interpolation="nearest"); ax[1, j].set_title("CLAHE"); ax[1, j].axis("off")
plt.suptitle("Imagens do treino sem e com CLAHE (canal L do Lab, clipLimit 2, grade 4 × 4)")
salvar_figura("clahe_amostras")
plt.show()
""")

# ---------------------------------------------------------------- 5 (definição dos modelos antes do teste do CLAHE)
md(r"""
### Modelos usados (definidos aqui porque o teste do CLAHE já usa a CNN própria)

**CNN própria.** Parte da arquitetura da prática do professor: três blocos convolução + *max pooling*, camada densa, *dropout* 0,3 e *softmax*. Foram acrescentados *batch normalization* (treino mais estável), *padding* `same` e *global average pooling* no lugar do `Flatten`. Com o *global average pooling*, a **mesma** rede, com o mesmo número de parâmetros, aceita 32 × 32 e 64 × 64. Assim a comparação sem/com upscaling muda só a entrada.

**MobileNetV2 pré-treinada (ImageNet).** O enunciado permite rede pré-treinada. A MobileNetV2 (SANDLER et al., 2018) foi treinada em imagens de 224 × 224, e é aqui que o upscaling deve fazer mais diferença: com entrada 32 × 32, o mapa de características final tem 1 × 1 pixel. O treino segue o roteiro de *transfer learning* do Keras: primeiro só a cabeça nova, com a base congelada; depois a rede inteira, com taxa de aprendizado 10 vezes menor.
""")
code(r"""
def camadas_aumento():
    # Aumento de dados: ativo só no treino (o Keras desliga essas camadas na inferência).
    return keras.Sequential([layers.RandomFlip("horizontal"),
                             layers.RandomTranslation(0.1, 0.1, fill_mode="reflect")], name="aumento")


def criar_cnn(tamanho):
    # Referência: arquitetura de 'IA/Resposta/Prática_CNN_correct.ipynb' (Conv 32/64/64 + MaxPooling,
    # Dense 64, Dropout 0,3, softmax). Acrescentados BatchNormalization, padding 'same' e
    # GlobalAveragePooling2D (a mesma rede aceita 32 x 32 e 64 x 64).
    entrada = layers.Input((tamanho, tamanho, 3))
    x = camadas_aumento()(entrada)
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
    return models.Model(entrada, saida, name=f"cnn_propria_{tamanho}")


def criar_mobilenet(tamanho):
    # MobileNetV2 pré-treinada (SANDLER et al., 2018), sem a camada de classificação do ImageNet.
    base = keras.applications.MobileNetV2(input_shape=(tamanho, tamanho, 3), include_top=False, weights="imagenet")
    base.trainable = False
    entrada = layers.Input((tamanho, tamanho, 3))
    x = camadas_aumento()(entrada)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)       # faixa [-1, 1] do pré-treino
    x = base(x, training=False)                         # BatchNorm da base em modo inferência
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    saida = layers.Dense(len(CLASSES), activation="softmax")(x)
    return models.Model(entrada, saida, name=f"mobilenetv2_{tamanho}"), base


def compilar(modelo, taxa):
    # Referência: compile da 'Prática_CNN_correct.ipynb' (adam + sparse_categorical_crossentropy + accuracy).
    modelo.compile(optimizer=keras.optimizers.Adam(taxa), loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def juntar_historicos(*historicos):
    juntos = {}
    for h in historicos:
        for chave, valores in h.history.items():
            juntos.setdefault(chave, []).extend(valores)
    return juntos


def treinar(tipo, Xtr, ytr, Xva, yva, epocas_cnn=None, verbose=2):
    # Treina a CNN própria ou a MobileNetV2 e devolve (modelo, histórico, segundos).
    tamanho = Xtr.shape[1]
    parada = callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)
    inicio = time.time()
    if tipo == "CNN própria":
        modelo = criar_cnn(tamanho)
        compilar(modelo, 1e-3)
        reduz = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)
        h = modelo.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epocas_cnn or EPOCAS_CNN,
                       batch_size=TAMANHO_LOTE, callbacks=[parada, reduz], verbose=verbose)
        historico = h.history
    else:
        modelo, base = criar_mobilenet(tamanho)
        compilar(modelo, 1e-3)                                   # fase 1: só a cabeça nova
        h1 = modelo.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCAS_PRE_CABECA,
                        batch_size=TAMANHO_LOTE, verbose=verbose)
        base.trainable = True                                    # fase 2: ajuste fino da rede inteira
        compilar(modelo, 1e-4)
        h2 = modelo.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCAS_PRE_AJUSTE,
                        batch_size=TAMANHO_LOTE, callbacks=[parada], verbose=verbose)
        historico = juntar_historicos(h1, h2)
    return modelo, historico, time.time() - inicio


criar_cnn(32).summary()
print("Parâmetros da CNN própria em 32 x 32:", criar_cnn(32).count_params(), "| em 64 x 64:", criar_cnn(64).count_params())
""")
code(r"""
keras.utils.set_random_seed(SEMENTE)
_, hist_sem, _ = treinar("CNN própria", x_treino, y_treino, x_val, y_val, epocas_cnn=EPOCAS_TESTE_CLAHE, verbose=0)
keras.utils.set_random_seed(SEMENTE)
_, hist_com, _ = treinar("CNN própria", aplicar_clahe_lote(x_treino), y_treino, aplicar_clahe_lote(x_val), y_val,
                         epocas_cnn=EPOCAS_TESTE_CLAHE, verbose=0)
val_sem_clahe, val_com_clahe = max(hist_sem["val_accuracy"]), max(hist_com["val_accuracy"])
USAR_CLAHE = val_com_clahe >= val_sem_clahe
print(f"Validação sem CLAHE: {val_sem_clahe:.4f} | com CLAHE: {val_com_clahe:.4f}")
print("Decisão:", "CLAHE entra na cadeia" if USAR_CLAHE else "CLAHE fica fora da cadeia (piorou a validação)")

if USAR_CLAHE:
    x_treino, x_val, x_teste_cadeia = aplicar_clahe_lote(x_treino), aplicar_clahe_lote(x_val), aplicar_clahe_lote(x_teste)
else:
    x_teste_cadeia = x_teste
""")

# ---------------------------------------------------------------- 4
md(r"""
## 4. Upscaling

Foram comparadas duas famílias de técnicas, todas disponíveis na OpenCV:

- **Interpolação** (`cv2.resize`): vizinho mais próximo, bilinear, bicúbica e Lanczos. Estimam os novos pixels por uma função fixa dos vizinhos e não criam detalhe novo.
- **Super-resolução por redes neurais** (`cv2.dnn_superres`, tutorial indicado no enunciado): **ESPCN** (SHI et al., 2016) e **FSRCNN** (DONG; LOY; TANG, 2016). São redes pequenas treinadas para reconstruir detalhes de alta frequência a partir da imagem pequena. O ESPCN usa convolução sub-pixel: a rede trabalha no tamanho pequeno e só reorganiza os canais em pixels no final, por isso é rápido. O EDSR e o LapSRN, também suportados pela OpenCV, foram descartados: o EDSR tem cerca de 38 MB e é dezenas de vezes mais lento por imagem, inviável para dezenas de milhares de imagens.

O enunciado alerta para não aumentar demais as imagens. Por isso foram usados fatores de 2 (64 × 64) para a CNN própria e 3 (96 × 96, o menor tamanho com pesos ImageNet publicados para a MobileNetV2) para a rede pré-treinada.
""")
code(r"""
# Modelos de super-resolução indicados no tutorial da OpenCV (dnn_superres).
URLS_SR = {
    "ESPCN_x2": "https://raw.githubusercontent.com/fannymonori/TF-ESPCN/master/export/ESPCN_x2.pb",
    "ESPCN_x3": "https://raw.githubusercontent.com/fannymonori/TF-ESPCN/master/export/ESPCN_x3.pb",
    "ESPCN_x4": "https://raw.githubusercontent.com/fannymonori/TF-ESPCN/master/export/ESPCN_x4.pb",
    "FSRCNN_x2": "https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x2.pb",
    "FSRCNN_x3": "https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x3.pb",
}
for nome, url in URLS_SR.items():
    destino = PASTA_SR / f"{nome}.pb"
    if not destino.exists():
        urllib.request.urlretrieve(url, destino)
print("Modelos de super-resolução:", sorted(p.name for p in PASTA_SR.glob("*.pb")))

INTERPOLACOES = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR,
                 "bicubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}
NOMES_METODOS = {"nearest": "Vizinho", "bilinear": "Bilinear", "bicubic": "Bicúbica",
                 "lanczos": "Lanczos", "espcn": "ESPCN", "fsrcnn": "FSRCNN"}
_modelos_sr = {}


def obter_sr(metodo, escala):
    # Referência: tutorial 'Upscaling images: single-output' da OpenCV (DnnSuperResImpl_create, readModel, setModel).
    chave = (metodo, escala)
    if chave not in _modelos_sr:
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(str(PASTA_SR / f"{metodo.upper()}_x{escala}.pb"))
        sr.setModel(metodo, escala)
        _modelos_sr[chave] = sr
    return _modelos_sr[chave]


def upscale(img_rgb, metodo, escala):
    # Aumenta uma imagem RGB uint8 pelo fator 'escala' com o método escolhido.
    if escala == 1:
        return img_rgb
    if metodo in INTERPOLACOES:
        return cv2.resize(img_rgb, None, fx=escala, fy=escala, interpolation=INTERPOLACOES[metodo])
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)          # a OpenCV trabalha em BGR
    return cv2.cvtColor(obter_sr(metodo, escala).upsample(bgr), cv2.COLOR_BGR2RGB)


def upscale_lote(X, metodo, escala):
    saida = np.empty((len(X), X.shape[1] * escala, X.shape[2] * escala, 3), dtype=np.uint8)
    for i, img in enumerate(X):
        saida[i] = upscale(img, metodo, escala)
    return saida
""")
md(r"""
### 4.1. Qualidade dos métodos de upscaling (PSNR e SSIM)

Não existe versão de alta resolução das imagens do CIFAR-10 para servir de referência. Por isso usamos o protocolo usual da área de super-resolução: cada imagem de teste de 32 × 32 é **reduzida para 16 × 16** (`INTER_AREA`), **ampliada de volta para 32 × 32** (fator 2) por cada método e comparada com a original por PSNR e SSIM, as mesmas métricas da M2. Também medimos o tempo médio por imagem, que define o custo de ampliar o dataset inteiro.
""")
code(r"""
N_AVALIACAO_SR = 1000
METODOS = ["nearest", "bilinear", "bicubic", "lanczos", "fsrcnn", "espcn"]
originais = x_teste[:N_AVALIACAO_SR]
reduzidas = np.stack([cv2.resize(img, (16, 16), interpolation=cv2.INTER_AREA) for img in originais])

qualidade = {}
for metodo in METODOS:
    inicio = time.perf_counter()
    ampliadas = upscale_lote(reduzidas, metodo, 2)
    ms = (time.perf_counter() - inicio) / len(reduzidas) * 1000
    psnr = np.mean([peak_signal_noise_ratio(o, a, data_range=255) for o, a in zip(originais, ampliadas)])
    ssim = np.mean([structural_similarity(o, a, data_range=255, channel_axis=2) for o, a in zip(originais, ampliadas)])
    qualidade[metodo] = {"psnr": psnr, "ssim": ssim, "ms": ms}

print(f"{'Método':<10} {'PSNR (dB)':>10} {'SSIM':>8} {'ms/imagem':>10}")
for metodo, q in qualidade.items():
    print(f"{NOMES_METODOS[metodo]:<10} {q['psnr']:>10.2f} {q['ssim']:>8.4f} {q['ms']:>10.3f}")

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
nomes = [NOMES_METODOS[m] for m in METODOS]
cores = ["#9aa0b5"] * 4 + ["#2a9d8f", "#6b4c9a"]
ax[0].bar(nomes, [qualidade[m]["psnr"] for m in METODOS], color=cores); ax[0].set_ylabel("PSNR (dB)")
ax[0].set_ylim(min(q["psnr"] for q in qualidade.values()) - 1, max(q["psnr"] for q in qualidade.values()) + 0.5)
ax[1].bar(nomes, [qualidade[m]["ssim"] for m in METODOS], color=cores); ax[1].set_ylabel("SSIM")
ax[1].set_ylim(min(q["ssim"] for q in qualidade.values()) - 0.02, 1)
for eixo in ax: eixo.grid(axis="y", alpha=0.3)
plt.suptitle(f"Upscaling x2 (16 → 32) em {N_AVALIACAO_SR} imagens de teste")
salvar_figura("qualidade_upscaling")
plt.show()
""")
code(r"""
# Comparação visual: imagem de teste 32 x 32 ampliada x3 (96 x 96) por cada método.
indice_exemplo = 7
pequena = x_teste[indice_exemplo]
fig, ax = plt.subplots(1, 7, figsize=(18, 3.4))
ax[0].imshow(pequena, interpolation="nearest"); ax[0].set_title("Original 32 × 32")
for eixo, metodo in zip(ax[1:], METODOS):
    escala = 3
    eixo.imshow(upscale(pequena, metodo, escala), interpolation="nearest")
    eixo.set_title(f"{NOMES_METODOS[metodo]} x3")
for eixo in ax: eixo.axis("off")
plt.suptitle(f"Upscaling para 96 × 96 - classe '{CLASSES_PT[y_teste[indice_exemplo]]}'")
salvar_figura("upscaling_visual")
plt.show()
""")
md(r"""
### 4.2. Método escolhido e aplicação ao dataset

O método de super-resolução usado nos experimentos é o de **maior PSNR** entre ESPCN e FSRCNN na avaliação acima. A interpolação **bicúbica** também é testada, porque é o upscaling "clássico" e mostra se o ganho vem da rede de super-resolução ou apenas do aumento de tamanho. As versões ampliadas de treino, validação e teste são geradas uma única vez e mantidas em memória.
""")
code(r"""
METODO_SR = max(["espcn", "fsrcnn"], key=lambda m: qualidade[m]["psnr"])
print("Super-resolução escolhida:", NOMES_METODOS[METODO_SR])

CONJUNTOS = {}   # (metodo, escala) -> (treino, validação, teste)
CONJUNTOS[(None, 1)] = (x_treino, x_val, x_teste_cadeia)


def preparar_conjunto(metodo, escala):
    if (metodo, escala) not in CONJUNTOS:
        inicio = time.time()
        CONJUNTOS[(metodo, escala)] = tuple(upscale_lote(X, metodo, escala) for X in (x_treino, x_val, x_teste_cadeia))
        tamanho = CONJUNTOS[(metodo, escala)][0].shape[1]
        print(f"{NOMES_METODOS[metodo]} x{escala} -> {tamanho} x {tamanho}: {time.time() - inicio:.1f} s")
    return CONJUNTOS[(metodo, escala)]


for metodo, escala in [("bicubic", 2), (METODO_SR, 2), ("bicubic", 3), (METODO_SR, 3)]:
    preparar_conjunto(metodo, escala)
""")

# ---------------------------------------------------------------- 5/6
md(r"""
## 5. Treinamento: sem upscaling × com upscaling

Seis experimentos: as duas redes, cada uma com entrada original (32 × 32), ampliada por interpolação bicúbica e ampliada por super-resolução. Todos usam os mesmos dados, a mesma semente, o mesmo aumento de dados e a mesma regra de parada antecipada (melhor época na validação).
""")
code(r"""
EXPERIMENTOS = [
    ("CNN própria", None, 1),
    ("CNN própria", "bicubic", 2),
    ("CNN própria", METODO_SR, 2),
    ("MobileNetV2", None, 1),
    ("MobileNetV2", "bicubic", 3),
    ("MobileNetV2", METODO_SR, 3),
]


def rotulo_upscaling(metodo, escala):
    return "sem upscaling" if escala == 1 else f"{NOMES_METODOS[metodo]} x{escala}"


RESULTADOS = []
for tipo, metodo, escala in EXPERIMENTOS:
    Xtr, Xva, Xte = preparar_conjunto(metodo, escala)
    print(f"\n===== {tipo} | {rotulo_upscaling(metodo, escala)} | entrada {Xtr.shape[1]} x {Xtr.shape[1]} =====")
    keras.utils.set_random_seed(SEMENTE)
    modelo, historico, segundos = treinar(tipo, Xtr, y_treino, Xva, y_val)
    perda, acuracia = modelo.evaluate(Xte, y_teste, verbose=0, batch_size=256)
    inicio = time.perf_counter()
    modelo.predict(Xte[:200], verbose=0, batch_size=200)
    ms_inferencia = (time.perf_counter() - inicio) / 200 * 1000
    RESULTADOS.append({"tipo": tipo, "metodo": metodo, "escala": escala, "tamanho": Xtr.shape[1],
                       "upscaling": rotulo_upscaling(metodo, escala), "acuracia_teste": float(acuracia),
                       "perda_teste": float(perda), "melhor_val": float(max(historico["val_accuracy"])),
                       "epocas": len(historico["loss"]), "segundos_treino": segundos,
                       "ms_inferencia": ms_inferencia, "parametros": modelo.count_params(),
                       "historico": historico, "modelo": modelo})
    print(f"Acurácia no teste: {acuracia:.4f} | treino: {segundos / 60:.1f} min | {len(historico['loss'])} épocas")
""")

md(r"""
## 6. Resultados

### 6.1. Acurácia no teste (10.000 imagens)
""")
code(r"""
print(f"{'Rede':<12} {'Upscaling':<15} {'Entrada':>8} {'Acurácia teste':>15} {'Melhor val.':>12} {'Épocas':>7} {'Treino (min)':>13} {'ms/img':>7}")
for r in RESULTADOS:
    print(f"{r['tipo']:<12} {r['upscaling']:<15} {r['tamanho']:>5} px {r['acuracia_teste'] * 100:>14.2f}% "
          f"{r['melhor_val'] * 100:>11.2f}% {r['epocas']:>7} {r['segundos_treino'] / 60:>13.1f} {r['ms_inferencia']:>7.2f}")

fig, ax = plt.subplots(figsize=(11, 4.5))
cores_upscaling = {"sem upscaling": "#9aa0b5", "Bicúbica": "#2a9d8f"}
posicoes = np.arange(len(RESULTADOS))
cores = [cores_upscaling.get(r["upscaling"].split(" x")[0], "#6b4c9a") for r in RESULTADOS]
barras = ax.bar(posicoes, [r["acuracia_teste"] * 100 for r in RESULTADOS], color=cores)
for barra, r in zip(barras, RESULTADOS):
    ax.text(barra.get_x() + barra.get_width() / 2, barra.get_height() + 0.5, f"{r['acuracia_teste'] * 100:.1f}%", ha="center")
ax.set_xticks(posicoes, [f"{r['tipo']}\n{r['upscaling']}\n({r['tamanho']} px)" for r in RESULTADOS], fontsize=9)
ax.axhline(80, color="#c0392b", linestyle="--", linewidth=1, label="meta do enunciado (80%)")
ax.set_ylabel("Acurácia no teste (%)"); ax.set_ylim(0, 100); ax.legend(loc="lower right"); ax.grid(axis="y", alpha=0.3)
ax.set_title("Comparação sem upscaling × com upscaling")
salvar_figura("comparacao_acuracia")
plt.show()
""")
md(r"""
### 6.2. Curvas de treino

Curvas de perda e acurácia de cada experimento (treino em linha contínua, validação tracejada), no formato da função `plot_history` da prática do professor.
""")
code(r"""
# Referência: função plot_history de 'Prática_CNN_correct.ipynb' (loss e accuracy de treino e validação).
fig, ax = plt.subplots(2, 2, figsize=(14, 8))
for linha, tipo in enumerate(["CNN própria", "MobileNetV2"]):
    for r in [r for r in RESULTADOS if r["tipo"] == tipo]:
        h = r["historico"]
        linha_plot, = ax[linha, 0].plot(h["loss"], label=f"{r['upscaling']} - treino")
        ax[linha, 0].plot(h["val_loss"], "--", color=linha_plot.get_color(), label=f"{r['upscaling']} - validação")
        ax[linha, 1].plot(h["accuracy"], color=linha_plot.get_color())
        ax[linha, 1].plot(h["val_accuracy"], "--", color=linha_plot.get_color())
    ax[linha, 0].set_title(f"{tipo} - perda"); ax[linha, 1].set_title(f"{tipo} - acurácia")
    ax[linha, 0].legend(fontsize=8)
    for eixo in ax[linha]: eixo.set_xlabel("Época"); eixo.grid(alpha=0.3)
plt.tight_layout()
salvar_figura("curvas_treino")
plt.show()
""")
md(r"""
### 6.3. Melhor modelo: matriz de confusão e relatório por classe

O modelo final é escolhido pela **maior acurácia de validação**, e não de teste, para que o teste continue sendo uma estimativa honesta. Ele é o modelo usado na inferência (seção 7) e na câmera.
""")
code(r"""
MELHOR = max(RESULTADOS, key=lambda r: r["melhor_val"])
modelo_final = MELHOR["modelo"]
X_teste_final = preparar_conjunto(MELHOR["metodo"], MELHOR["escala"])[2]
print(f"Modelo final: {MELHOR['tipo']} | {MELHOR['upscaling']} | entrada {MELHOR['tamanho']} px")
print(f"Acurácia no teste: {MELHOR['acuracia_teste'] * 100:.2f}%")

# Referência: matriz de confusão e classification_report de 'Prática_CNN_correct.ipynb'.
probs_teste = modelo_final.predict(X_teste_final, verbose=0, batch_size=256)
y_pred = np.argmax(probs_teste, axis=1)
cm = confusion_matrix(y_teste, y_pred)
print(classification_report(y_teste, y_pred, target_names=CLASSES_PT, digits=3))


def plot_confusion_matrix(cm, classes, normalize=False, title="Matriz de confusão"):
    cm_plot = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis] if normalize else cm
    plt.figure(figsize=(8, 7))
    plt.imshow(cm_plot, interpolation="nearest", cmap="Purples")
    plt.title(title); plt.colorbar()
    marcas = np.arange(len(classes))
    plt.xticks(marcas, classes, rotation=45); plt.yticks(marcas, classes)
    fmt = ".2f" if normalize else "d"
    limiar = cm_plot.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm_plot[i, j], fmt), ha="center", fontsize=8,
                 color="white" if cm_plot[i, j] > limiar else "black")
    plt.ylabel("Classe verdadeira"); plt.xlabel("Classe predita"); plt.tight_layout()


plot_confusion_matrix(cm, CLASSES_PT, normalize=True, title=f"Matriz de confusão normalizada - {MELHOR['tipo']} ({MELHOR['upscaling']})")
salvar_figura("matriz_confusao")
plt.show()
""")
code(r"""
# Pares de classes mais confundidos e exemplos de erros.
confusoes = [(cm[i, j], CLASSES_PT[i], CLASSES_PT[j]) for i in range(10) for j in range(10) if i != j]
confusoes.sort(reverse=True)
print("Confusões mais frequentes (verdadeira -> predita):")
for n, verdadeira, predita in confusoes[:5]:
    print(f"  {verdadeira:>10} -> {predita:<10} {n} imagens")

erros = np.flatnonzero(y_pred != y_teste)[:10]
fig, ax = plt.subplots(2, 5, figsize=(13, 6))
for eixo, i in zip(ax.ravel(), erros):
    eixo.imshow(x_teste[i], interpolation="nearest"); eixo.axis("off")
    eixo.set_title(f"real: {CLASSES_PT[y_teste[i]]}\npred: {CLASSES_PT[y_pred[i]]} ({probs_teste[i].max() * 100:.0f}%)", fontsize=9)
plt.suptitle("Exemplos de erros do modelo final (imagens originais 32 × 32)")
salvar_figura("erros")
plt.show()
""")

# ---------------------------------------------------------------- 7
md(r"""
## 7. Inferência com exibição da imagem e do score

A função `classificar` aplica a **mesma cadeia do treino** a qualquer imagem: recorte quadrado central, suavização Gaussiana + `INTER_AREA` até 32 × 32, CLAHE (se escolhido na seção 3.2), upscaling pelo método do modelo final e a CNN. Ela exibe a imagem original, a versão 32 × 32, a versão ampliada que entra na rede e as cinco classes mais prováveis, junto com a **acurácia do modelo no teste**, como pede o enunciado.

Para testar outra imagem na apresentação, basta colocar o arquivo em `imagens_teste/` (ou, no Colab, enviá-lo pela célula de upload) e rodar a célula de novo.
""")
code(r"""
def preparar_para_modelo(img_rgb, metodo=None, escala=None):
    metodo = MELHOR["metodo"] if metodo is None else metodo
    escala = MELHOR["escala"] if escala is None else escala
    pequena = img_rgb if img_rgb.shape[:2] == (32, 32) else reduzir_para_cifar(img_rgb)
    if USAR_CLAHE:
        pequena = aplicar_clahe(pequena)
    return pequena, upscale(pequena, metodo, escala)


def classificar(img_rgb, titulo="", classe_real=None, modelo=None):
    modelo = modelo_final if modelo is None else modelo
    pequena, ampliada = preparar_para_modelo(img_rgb)
    probs = modelo.predict(ampliada[None].astype("float32"), verbose=0)[0]
    ordem = np.argsort(probs)[::-1][:5]

    fig, ax = plt.subplots(1, 4, figsize=(17, 4), gridspec_kw={"width_ratios": [1, 1, 1, 1.4]})
    ax[0].imshow(img_rgb); ax[0].set_title(f"Imagem de entrada {img_rgb.shape[1]} × {img_rgb.shape[0]}")
    ax[1].imshow(pequena, interpolation="nearest"); ax[1].set_title("Pré-processada 32 × 32")
    ax[2].imshow(ampliada, interpolation="nearest"); ax[2].set_title(f"{MELHOR['upscaling']} → {ampliada.shape[0]} × {ampliada.shape[0]}")
    for eixo in ax[:3]: eixo.axis("off")
    ax[3].barh([CLASSES_PT[i] for i in ordem][::-1], probs[ordem][::-1] * 100, color="#6b4c9a")
    ax[3].set_xlim(0, 100); ax[3].set_xlabel("Probabilidade (%)")
    for k, i in enumerate(ordem[::-1]):
        ax[3].text(probs[i] * 100 + 1, k, f"{probs[i] * 100:.1f}%", va="center")
    real = f" | classe real: {classe_real}" if classe_real else ""
    fig.suptitle(f"{titulo}  Predição: {CLASSES_PT[ordem[0]]} ({probs[ordem[0]] * 100:.1f}%){real}  |  "
                 f"Acurácia do modelo no teste: {MELHOR['acuracia_teste'] * 100:.2f}%", fontsize=12)
    plt.tight_layout()
    return CLASSES_PT[ordem[0]], float(probs[ordem[0]])


# Imagens do conjunto de teste
for i in (0, 12, 25):
    classificar(x_teste[i], titulo=f"Teste #{i}.", classe_real=CLASSES_PT[y_teste[i]])
    salvar_figura(f"inferencia_teste_{i}")
    plt.show()
""")
code(r"""
# Imagens externas ao CIFAR-10: foto do gato Chelsea (scikit-image) e imagens da pasta imagens_teste/.
classificar(skdata.chelsea(), titulo="Foto externa (gato).", classe_real="gato")
salvar_figura("inferencia_externa_gato")
plt.show()

if EM_COLAB and False:   # troque para True para enviar uma imagem no Colab
    from google.colab import files
    for nome, conteudo in files.upload().items():
        (PASTA_IMAGENS / nome).write_bytes(conteudo)

for caminho in sorted(PASTA_IMAGENS.glob("*")):
    img = cv2.imread(str(caminho))
    if img is None:
        continue
    classificar(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), titulo=f"{caminho.name}.")
    salvar_figura(f"inferencia_{caminho.stem}")
    plt.show()
""")

# ---------------------------------------------------------------- 8
md(r"""
## 8. Salvar o modelo (usado pela câmera)

O modelo final e um `config.json` com o tamanho de entrada, o método de upscaling e o uso do CLAHE são gravados em `modelo_m3/`. O script `webcam_cifar10.py` lê esses arquivos e aplica a mesma cadeia em cada quadro da câmera, com inferência em CPU. No Colab, baixe a pasta `modelo_m3/` para o computador que vai rodar a câmera.
""")
code(r"""
arquivo_modelo = "modelo_final.keras"
modelo_final.save(PASTA_MODELO / arquivo_modelo)
configuracao = {
    "arquivo_modelo": arquivo_modelo,
    "rede": MELHOR["tipo"],
    "tamanho_entrada": MELHOR["tamanho"],
    "metodo_upscaling": MELHOR["metodo"] or "bicubic",
    "escala": MELHOR["escala"],
    "usar_clahe": bool(USAR_CLAHE),
    "classes": CLASSES_PT,
    "acuracia_teste": MELHOR["acuracia_teste"],
}
(PASTA_MODELO / "config.json").write_text(json.dumps(configuracao, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(configuracao, indent=2, ensure_ascii=False))

# Resumo numérico salvo para o relatório.
resumo = {"modo_completo": MODO_COMPLETO, "n_treino": int(len(x_treino)), "n_val": int(len(x_val)), "n_teste": int(len(x_teste)),
          "val_sem_clahe": float(val_sem_clahe), "val_com_clahe": float(val_com_clahe), "usar_clahe": bool(USAR_CLAHE),
          "metodo_sr": METODO_SR, "qualidade_upscaling": qualidade,
          "resultados": [{k: v for k, v in r.items() if k not in ("modelo", "historico")} for r in RESULTADOS],
          "historicos": {f"{r['tipo']} | {r['upscaling']}": r["historico"] for r in RESULTADOS},
          "confusoes": [(int(n), a, b) for n, a, b in confusoes[:5]]}
(PASTA_FIG / "resumo_resultados.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
""")

# ---------------------------------------------------------------- 9
md(r"""
## 9. Discussão dos resultados

Os números abaixo são calculados a partir da execução corrente (nada é copiado de execuções antigas). A célula seguinte compara cada rede sem e com upscaling.
""")
code(r"""
def resultado(tipo, metodo, escala):
    return next(r for r in RESULTADOS if r["tipo"] == tipo and r["metodo"] == metodo and r["escala"] == escala)


print("Ganho do upscaling (pontos percentuais de acurácia no teste):")
for tipo, escala in [("CNN própria", 2), ("MobileNetV2", 3)]:
    base = resultado(tipo, None, 1)
    bic = resultado(tipo, "bicubic", escala)
    sr = resultado(tipo, METODO_SR, escala)
    print(f"\n{tipo}: sem upscaling {base['acuracia_teste'] * 100:.2f}%")
    for r in (bic, sr):
        ganho = (r["acuracia_teste"] - base["acuracia_teste"]) * 100
        custo = r["segundos_treino"] / base["segundos_treino"]
        print(f"  {r['upscaling']:<12} {r['acuracia_teste'] * 100:.2f}%  ({ganho:+.2f} p.p.; treino {custo:.1f}x mais longo; "
              f"inferência {r['ms_inferencia']:.2f} ms/img)")
    diferenca = (sr["acuracia_teste"] - bic["acuracia_teste"]) * 100
    print(f"  {NOMES_METODOS[METODO_SR]} - Bicúbica: {diferenca:+.2f} p.p.")

q_sr, q_bic = qualidade[METODO_SR], qualidade["bicubic"]
print(f"\nQualidade do upscaling x2: {NOMES_METODOS[METODO_SR]} {q_sr['psnr']:.2f} dB / SSIM {q_sr['ssim']:.4f} "
      f"contra bicúbica {q_bic['psnr']:.2f} dB / SSIM {q_bic['ssim']:.4f}.")
print(f"Modelo final: {MELHOR['tipo']} com {MELHOR['upscaling']}, {MELHOR['acuracia_teste'] * 100:.2f}% no teste "
      f"({'atinge' if MELHOR['acuracia_teste'] >= 0.8 else 'não atinge'} a meta de 80%).")
""")
md(r"""
**Pontos de análise**

- **Por que o upscaling ajuda tanto a rede pré-treinada.** Os filtros da MobileNetV2 foram aprendidos em objetos de dezenas de pixels. Em 32 × 32, cinco reduções de resolução por *stride* levam o mapa final a 1 × 1, a rede perde a organização espacial e a acurácia fica perto do acaso. Em 96 × 96, o mapa final tem 3 × 3 e os objetos ficam numa escala mais próxima à do pré-treino.
- **Por que quase não muda a CNN própria.** Treinada do zero, ela aprende os filtros diretamente na escala de 32 × 32. A imagem ampliada não tem informação nova, então o upscaling só dobra o custo, com variações de acurácia da ordem do ruído entre execuções.
- **Super-resolução × bicúbica.** A super-resolução tem PSNR e SSIM um pouco maiores no teste 16 → 32. Na MobileNetV2, isso se converteu em alguns pontos a mais de acurácia: os filtros pré-treinados no ImageNet esperam fotos nítidas, e a imagem bicúbica ampliada parece uma foto desfocada. Nas curvas, com a bicúbica a perda de validação volta a subir mais cedo (sobreajuste). Na CNN própria, a diferença entre os dois métodos é desprezível. Como cada configuração foi treinada uma única vez, o ganho deveria ser confirmado com várias sementes.
- **Imagem fora do dataset.** A imagem do leopardo da M2 é classificada com alta confiança numa classe errada: o leopardo não existe no CIFAR-10, a foto é em tons de cinza (o treino é colorido) e o recorte central corta a cabeça. A probabilidade da *softmax* não mede certeza fora da distribuição do treino.
- **Custo.** Ampliar 3 vezes multiplica o número de pixels por 9. O tempo de treino e de inferência cresce na mesma ordem, o que confirma o alerta do enunciado sobre ampliar demais.
- **Erros.** As confusões se concentram em classes visualmente parecidas em baixa resolução (gato × cachorro, automóvel × caminhão, cervo × cavalo). Nessas classes a diferença está em detalhes finos (focinho, orelhas, formato da carroceria) que 32 × 32 pixels mal representam.
- **Imagens externas e câmera.** Uma foto externa precisa da redução com anti-aliasing (seção 3.1) para parecer com o CIFAR-10. Fundos muito diferentes dos do dataset e objetos que não ocupam o quadro todo continuam sendo a principal causa de erro na câmera. Por isso o script mostra o recorte quadrado central que é classificado.

## 10. Conclusão

O notebook implementou a cadeia completa pedida no enunciado: pré-processamento com OpenCV (anti-aliasing antes da redução, CLAHE testado e normalização com aumento de dados), comparação de seis técnicas de upscaling por PSNR, SSIM e tempo, e treino de duas CNNs sem e com upscaling, com o teste oficial de 10.000 imagens. Os valores finais e o ganho de cada configuração são impressos pela célula de discussão acima. O modelo final é salvo e reutilizado na inferência de imagens externas e na câmera.

## Referências

- DONG, C.; LOY, C. C.; TANG, X. Accelerating the super-resolution convolutional neural network. In: *European Conference on Computer Vision (ECCV)*, 2016.
- GONZALEZ, R. C.; WOODS, R. E. *Processamento digital de imagens*. 3. ed. São Paulo: Pearson Prentice Hall, 2010.
- KRIZHEVSKY, A. *Learning multiple layers of features from tiny images*. Technical report, University of Toronto, 2009.
- OPENCV. *Super Resolution: upscaling images, single-output* (dnn_superres). Disponível em: https://docs.opencv.org/4.x/d5/d29/tutorial_dnn_superres_upscale_image_single.html.
- SANDLER, M. et al. MobileNetV2: inverted residuals and linear bottlenecks. In: *IEEE CVPR*, 2018.
- SHI, W. et al. Real-time single image and video super-resolution using an efficient sub-pixel convolutional neural network. In: *IEEE CVPR*, 2016.
- VIEL, F. *ColabProjects: IA e PDI*. GitHub, 2026. Disponível em: https://github.com/VielF/ColabProjects.
- ZUIDERVELD, K. Contrast limited adaptive histogram equalization. In: *Graphics Gems IV*. Academic Press, 1994.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = celulas
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}}
nbf.write(nb, SAIDA)
print("ok", SAIDA, len(celulas), "células")
