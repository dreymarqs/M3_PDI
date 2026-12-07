"""Mosaico para a capa dos slides: metade esquerda de cada imagem em 32 px (blocos), metade direita com super-resolucao."""
import os
import pickle
from pathlib import Path

import cv2
import numpy as np

PASTA = Path(os.environ.get("M3_PASTA", r"C:\Users\nilson.hoffmann\TRUST_TECH\TrabalhoM3"))
LOTE = Path.home() / ".keras" / "datasets" / "cifar-10-batches-py-target" / "cifar-10-batches-py" / "test_batch"
with open(LOTE, "rb") as f:  # lote oficial do CIFAR-10 no cache local do Keras
    d = pickle.load(f, encoding="bytes")
X = np.asarray(d[b"data"] if b"data" in d else d["data"], np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

sr = cv2.dnn_superres.DnnSuperResImpl_create()
sr.readModel(str(PASTA.parent / "modelos_sr" / "ESPCN_x3.pb") if not (PASTA / "modelos_sr").exists() else str(PASTA / "modelos_sr" / "ESPCN_x3.pb"))
sr.setModel("espcn", 3)

colunas, linhas, lado = 5, 6, 192
indices = [3, 6, 10, 21, 29, 33, 41, 52, 61, 70, 80, 90, 101, 112, 120, 133, 140, 151, 160, 172, 181, 190, 200, 211, 222, 230, 241, 250, 262, 270]
mosaico = np.zeros((linhas * lado, colunas * lado, 3), np.uint8)
for k, i in enumerate(indices[: colunas * linhas]):
    bgr = cv2.cvtColor(X[i], cv2.COLOR_RGB2BGR)
    blocos = cv2.resize(bgr, (lado, lado), interpolation=cv2.INTER_NEAREST)
    nitida = cv2.resize(sr.upsample(bgr), (lado, lado), interpolation=cv2.INTER_CUBIC)
    tile = nitida.copy()
    tile[:, : lado // 2] = blocos[:, : lado // 2]
    y, x = (k // colunas) * lado, (k % colunas) * lado
    mosaico[y:y + lado, x:x + lado] = tile
mosaico = (mosaico.astype(np.float32) * 0.78).astype(np.uint8)   # escurece para combinar com o fundo da capa
(PASTA / "figuras").mkdir(exist_ok=True)
cv2.imwrite(str(PASTA / "figuras" / "upscaling_capa.png"), mosaico)
print("ok", mosaico.shape)
