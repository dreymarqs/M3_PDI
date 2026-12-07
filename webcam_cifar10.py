"""Classificacao CIFAR-10 pela camera (pontuacao extra do Projeto M3).

Usa o modelo treinado no notebook ``Trabalho_M3_Nilson_Andrey.ipynb`` e a mesma
cadeia de pre-processamento e upscaling do treino:

    quadro da camera -> recorte quadrado central -> suavizacao Gaussiana
    (anti-aliasing) -> reducao para 32 x 32 (INTER_AREA) -> CLAHE (se o
    notebook escolheu) -> upscaling pelo metodo do modelo final -> CNN.

A inferencia roda em CPU. Uso:

    python webcam_cifar10.py                 # camera 0
    python webcam_cifar10.py --camera 1      # outra camera
    python webcam_cifar10.py --imagem foto.jpg   # classifica um arquivo

Teclas na janela da camera:
    ESPACO  captura o quadro e mostra a classificacao
    C       liga/desliga a classificacao continua (a cada quadro)
    S       salva o ultimo quadro capturado em capturas/
    ESC/Q   sai
"""

from __future__ import annotations

import argparse
import json
import os
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

PASTA = Path(__file__).resolve().parent
PASTA_MODELO = PASTA / "modelo_m3"
PASTA_SR = PASTA / "modelos_sr"
PASTA_CAPTURAS = PASTA / "capturas"

COR_GUIA = (60, 200, 120)
COR_TEXTO = (255, 255, 255)
COR_FUNDO = (40, 30, 30)
ALTURA_MIN_TELA = 320   # o painel (miniaturas + top-3) precisa deste espaco
LARGURA_MIN_TELA = 440


def sem_acento(texto: str) -> str:
    """Remove acentos: cv2.putText so desenha ASCII ("aviao", nao "avi??o")
    e cv2.imwrite no Windows grava nomes acentuados com caracteres trocados."""
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")


def carregar_configuracao() -> dict:
    """Le o config.json salvo pelo notebook junto com o modelo."""
    caminho = PASTA_MODELO / "config.json"
    if not caminho.exists():
        raise SystemExit(
            f"Nao encontrei {caminho}. Rode o notebook ate a secao "
            "'Salvar o modelo' e copie a pasta modelo_m3/ para esta pasta."
        )
    with open(caminho, encoding="utf-8") as arquivo:
        return json.load(arquivo)


def criar_upscaler(config: dict):
    """Cria a funcao de upscaling identica a usada no treino."""
    metodo = config["metodo_upscaling"]
    escala = int(config["escala"])
    if escala == 1:
        return lambda img_bgr: img_bgr
    if metodo in ("espcn", "fsrcnn", "lapsrn", "edsr"):
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(str(PASTA_SR / f"{metodo.upper()}_x{escala}.pb"))
        sr.setModel(metodo, escala)
        return sr.upsample
    interpolacoes = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    interp = interpolacoes[metodo]
    return lambda img_bgr: cv2.resize(
        img_bgr, None, fx=escala, fy=escala, interpolation=interp
    )


def recorte_quadrado_central(img_bgr: np.ndarray) -> np.ndarray:
    """Recorta o maior quadrado central (CIFAR-10 tem imagens quadradas)."""
    altura, largura = img_bgr.shape[:2]
    lado = min(altura, largura)
    y0 = (altura - lado) // 2
    x0 = (largura - lado) // 2
    return img_bgr[y0:y0 + lado, x0:x0 + lado]


def reduzir_para_cifar(img_bgr: np.ndarray, lado: int = 32) -> np.ndarray:
    """Suaviza (anti-aliasing) e reduz para 32 x 32, como no notebook."""
    quadrado = recorte_quadrado_central(img_bgr)
    fator = quadrado.shape[0] / lado
    if fator > 2:
        sigma = 0.5 * fator
        quadrado = cv2.GaussianBlur(quadrado, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return cv2.resize(quadrado, (lado, lado), interpolation=cv2.INTER_AREA)


def aplicar_clahe_bgr(img_bgr: np.ndarray, limite: float = 2.0, grade: int = 4) -> np.ndarray:
    """CLAHE so na luminancia (canal L do Lab), igual ao notebook."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=limite, tileGridSize=(grade, grade)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


class Classificador:
    """Aplica pre-processamento, upscaling e a CNN salva pelo notebook."""

    def __init__(self) -> None:
        import keras  # importado aqui para a ajuda (--help) abrir rapido

        self.config = carregar_configuracao()
        self.classes = self.config["classes"]
        self.tamanho = int(self.config["tamanho_entrada"])
        self.upscale = criar_upscaler(self.config)
        self.modelo = keras.models.load_model(
            PASTA_MODELO / self.config["arquivo_modelo"], compile=False
        )
        # aquece o modelo para a primeira inferencia nao ficar lenta
        self.modelo.predict(np.zeros((1, self.tamanho, self.tamanho, 3), "float32"), verbose=0)

    def preparar(self, img_bgr: np.ndarray):
        pequena = reduzir_para_cifar(img_bgr)
        if self.config.get("usar_clahe"):
            pequena = aplicar_clahe_bgr(pequena)
        ampliada = self.upscale(pequena)
        if ampliada.shape[0] != self.tamanho:
            ampliada = cv2.resize(ampliada, (self.tamanho, self.tamanho), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(ampliada, cv2.COLOR_BGR2RGB).astype("float32")
        return pequena, ampliada, rgb[None, ...]

    def classificar(self, img_bgr: np.ndarray):
        inicio = time.perf_counter()
        pequena, ampliada, entrada = self.preparar(img_bgr)
        probs = self.modelo.predict(entrada, verbose=0)[0]
        ms = (time.perf_counter() - inicio) * 1000
        ordem = np.argsort(probs)[::-1]
        top = [(self.classes[i], float(probs[i])) for i in ordem[:3]]
        return top, pequena, ampliada, ms


def desenhar_resultado(quadro: np.ndarray, top, pequena, ampliada, ms: float) -> np.ndarray:
    """Monta o painel: quadro, entrada 32x32, imagem ampliada e top-3."""
    tela = quadro.copy()
    altura, largura = tela.shape[:2]
    # imagens pequenas (ex.: 32 x 32 do CIFAR-10) sao ampliadas so para exibir, senao o painel nao cabe
    fator_tela = max(1.0, ALTURA_MIN_TELA / altura, LARGURA_MIN_TELA / largura)
    if fator_tela > 1:
        interp = cv2.INTER_NEAREST if min(altura, largura) <= 64 else cv2.INTER_LINEAR
        tela = cv2.resize(tela, None, fx=fator_tela, fy=fator_tela, interpolation=interp)
        altura, largura = tela.shape[:2]
    lado = min(altura, largura)
    y0, x0 = (altura - lado) // 2, (largura - lado) // 2
    cv2.rectangle(tela, (x0, y0), (x0 + lado, y0 + lado), COR_GUIA, 2)

    miniatura = 128
    peq = cv2.resize(pequena, (miniatura, miniatura), interpolation=cv2.INTER_NEAREST)
    amp = cv2.resize(ampliada, (miniatura, miniatura), interpolation=cv2.INTER_AREA)
    tela[10:10 + miniatura, 10:10 + miniatura] = peq
    tela[10:10 + miniatura, 20 + miniatura:20 + 2 * miniatura] = amp
    cv2.putText(tela, "32x32", (14, 30 + miniatura), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR_TEXTO, 1)
    cv2.putText(tela, "upscaling", (24 + miniatura, 30 + miniatura), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR_TEXTO, 1)

    y = altura - 20 - 30 * len(top)
    cv2.rectangle(tela, (0, y - 30), (420, altura), COR_FUNDO, -1)
    for posicao, (nome, prob) in enumerate(top):
        texto = f"{posicao + 1}. {sem_acento(nome)}: {prob * 100:5.1f}%"
        escala = 0.9 if posicao == 0 else 0.7
        cv2.putText(tela, texto, (12, y + 30 * posicao), cv2.FONT_HERSHEY_SIMPLEX, escala, COR_TEXTO, 2)
    cv2.putText(tela, f"{ms:.0f} ms (CPU)", (12, altura - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR_TEXTO, 1)
    return tela


def rodar_imagem(caminho: str) -> None:
    img = cv2.imread(caminho)
    if img is None:
        raise SystemExit(f"Nao consegui abrir {caminho}")
    clf = Classificador()
    top, pequena, ampliada, ms = clf.classificar(img)
    for nome, prob in top:
        print(f"{nome:12s} {prob * 100:6.2f}%")
    print(f"Acuracia do modelo no teste: {clf.config.get('acuracia_teste', float('nan')) * 100:.2f}%")
    cv2.imshow("Classificacao CIFAR-10", desenhar_resultado(img, top, pequena, ampliada, ms))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def rodar_camera(indice: int) -> None:
    clf = Classificador()
    camera = cv2.VideoCapture(indice, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(indice)
    if not camera.isOpened():
        raise SystemExit(f"Nao consegui abrir a camera {indice}")
    print("ESPACO captura | C continuo | S salva | ESC sai")
    print(f"Acuracia do modelo no teste: {clf.config.get('acuracia_teste', float('nan')) * 100:.2f}%")
    continuo = False
    ultimo = None
    try:
        while True:
            ok, quadro = camera.read()
            if not ok:
                break
            if continuo:
                ultimo = (quadro.copy(), *clf.classificar(quadro))
                tela = desenhar_resultado(quadro, *ultimo[1:])
            else:
                tela = quadro.copy()
                altura, largura = tela.shape[:2]
                lado = min(altura, largura)
                y0, x0 = (altura - lado) // 2, (largura - lado) // 2
                cv2.rectangle(tela, (x0, y0), (x0 + lado, y0 + lado), COR_GUIA, 2)
                cv2.putText(tela, "ESPACO: classificar  C: continuo  ESC: sair", (10, altura - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COR_TEXTO, 2)
            cv2.imshow("Camera - CIFAR-10", tela)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (27, ord("q")):
                break
            if tecla == ord("c"):
                continuo = not continuo
            if tecla == ord(" "):
                ultimo = (quadro.copy(), *clf.classificar(quadro))
                top = ultimo[1]
                print(" | ".join(f"{n} {p * 100:.1f}%" for n, p in top))
                cv2.imshow("Resultado", desenhar_resultado(quadro, *ultimo[1:]))
            if tecla == ord("s") and ultimo is not None:
                PASTA_CAPTURAS.mkdir(exist_ok=True)
                nome = PASTA_CAPTURAS / f"captura_{time.strftime('%H%M%S')}_{sem_acento(ultimo[1][0][0])}.png"
                cv2.imwrite(str(nome), ultimo[0])
                print(f"salvo em {nome}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Classificacao CIFAR-10 pela camera ou por arquivo")
    parser.add_argument("--camera", type=int, default=0, help="indice da camera (padrao 0)")
    parser.add_argument("--imagem", help="classifica um arquivo de imagem em vez da camera")
    args = parser.parse_args()
    if args.imagem:
        rodar_imagem(args.imagem)
    else:
        rodar_camera(args.camera)


if __name__ == "__main__":
    main()
