# Projeto M3 - Classificação de imagens com CNN e upscaling

Processamento de Imagens - Ciência da Computação / UNIVALI. Professor: Felipe Viel. Integrantes: Nilson e Andrey.

Classificação do **CIFAR-10** com redes neurais convolucionais, comparando o treino **sem upscaling** (32 × 32) e **com upscaling** (interpolação bicúbica e super-resolução da OpenCV, `dnn_superres`).

## Resultado

Teste oficial completo (10.000 imagens), treino em CPU com recorte estratificado de 10.000 imagens:

| Rede | Sem upscaling | Bicúbica | FSRCNN |
|---|---|---|---|
| CNN própria (32 → 64 px) | 65,96% | 66,84% | 65,15% |
| MobileNetV2 pré-treinada (32 → 96 px) | 18,80% | 79,14% | **84,16%** |

Modelo final: MobileNetV2 + FSRCNN × 3, com **84,16%** de acurácia no teste.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `Trabalho_M3_Nilson_Andrey.ipynb` | Notebook principal, pré-executado (pré-processamento, upscaling, treino, resultados, inferência) |
| `webcam_cifar10.py` | Pontuação extra: classificação pela câmera ou por arquivo, inferência em CPU |
| `modelo_m3/` | Modelo final (`modelo_final.keras`) e `config.json` com a cadeia de pré-processamento |
| `modelos_sr/` | Modelos de super-resolução ESPCN e FSRCNN (baixados pelo notebook se faltarem) |
| `imagens_teste/` | Imagens externas classificadas na seção 7 do notebook (coloque aqui novas imagens) |
| `figuras/` | Figuras geradas pelo notebook, `resumo_resultados.json` e `qualidade_upscaling_validacao.json` (conferência da escolha do upscaling na validação) |
| `Relatorio_M3_Nilson_Andrey.pdf` | Relatório acadêmico |
| `Apresentacao_M3_Nilson_Andrey.pptx` / `.pdf` | Slides da apresentação |
| `ferramentas/` | Geradores do notebook, do relatório e dos slides (leem `figuras/resumo_resultados.json`); `exportar.ps1` gera os PDFs pelo Word/PowerPoint |

## Como executar

**Google Colab (recomendado para treinar):** abra o notebook, ative a GPU e execute tudo. Com GPU ele usa as 50.000 imagens de treino e mais épocas.

**Local:**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
jupyter notebook Trabalho_M3_Nilson_Andrey.ipynb
```

Use a OpenCV **4.x** (`opencv-contrib-python<5`): a série 5.x não lê os modelos `.pb` do tutorial `dnn_superres`.

## Câmera e imagens avulsas

```bash
python webcam_cifar10.py                  # câmera 0
python webcam_cifar10.py --camera 1       # outra câmera
python webcam_cifar10.py --imagem foto.jpg
```

Teclas: `ESPAÇO` classifica o quadro, `C` liga a classificação contínua, `S` salva a captura, `ESC` sai. O quadrado verde marca a região classificada: o objeto (carro, avião, navio, cachorro, gato, cavalo, pássaro...) deve ocupar quase todo o quadrado.
