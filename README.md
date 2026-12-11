# 🎥 VideoMAE Anomaly Detector — ONNX INT8 (CPU Inference)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://video-transformer-anomaly-detector-6uwsqn3ensrxkpi5o77scz.streamlit.app) [![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20INT8-yellow)](https://huggingface.co/enio-cancian/videomae-anomaly-int8)


![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-INT8_Quantized-005CED?logo=onnx&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)
![CI](https://img.shields.io/badge/GitHub_Actions-Pytest_CI-2088FF?logo=githubactions&logoColor=white)

Pipeline *end-to-end* de **Visão Computacional e MLOps** para **detecção de anomalias em vídeo (CCTV / monitoramento de segurança)** utilizando a arquitetura **VideoMAE (Video Masked Autoencoders — Vision Transformer)**. O modelo foi exportado para **ONNX** e quantizado dinamicamente para **INT8**, viabilizando inferência diretamente em **CPU** com interface interativa em **Streamlit**.

---

## 🎯 Contexto de Negócio & Problema

Sistemas tradicionais de monitoramento por câmeras (CCTV) sofrem com fadiga operacional humana e alto custo de infraestrutura quando dependem de GPUs dedicadas para inferência em tempo real.

* **Por que Vision Transformers (VideoMAE)?** Ao contrário de CNNs 2D que analisam quadros isolados, o VideoMAE processa **janelas espaço-temporais de 16 frames** simultaneamente, capturando acelerações bruscas, trajetórias atípicas, quedas e interações anômalas entre objetos e ambiente.
* **Por que Quantização ONNX INT8?** Reduz drasticamente o tamanho do modelo e o consumo de memória RAM, permitindo rodar um Transformer de vídeo em servidores CPU comuns ou *edge devices* sem degradação severa de acurácia.

---

## 🏗️ Arquitetura do Pipeline

1. **📥 Ingestão Multi-Fonte (`app.py`):**
   * **Upload local:** Suporte a arquivos `.mp4`, `.avi` e `.mov`.
   * **Streaming / URL:** Integração com `yt-dlp` para download e análise direta de links (YouTube, Shorts ou URLs `.mp4`), com trava configurável de duração máxima para proteger a CPU.
2. **🎞️ Amostragem Espaço-Temporal (`src/inference.py`):**
   * Extração de quadros via OpenCV e montagem de clipes deslizantes de **16 frames** (`224x224` RGB).
   * Controle dinâmico de **`stride`** (`8`, `16` ou `32` frames) para balancear resolução temporal vs. tempo de processamento.
3. **⚡ Inferência Otimizada (ONNX Runtime INT8):**
   * Execução determinística em CPU sobre o grafo quantizado (`videomae_anomaly_int8.onnx`), retornando a probabilidade de anomalia e a latência por janela em milissegundos.
4. **📊 Telemetria & Alerta (Streamlit):**
   * Série temporal de probabilidade de anomalia sobreposta ao limiar (*threshold*) configurado.
   * Métricas consolidadas (clipes analisados, total de anomalias, probabilidade máxima e latência média) e tabela filtrada de eventos críticos.

---

## 📊 Benchmark & Otimização (Validação)

| Métrica / Especificação | Resultado | Observação Técnica |
| :--- | :--- | :--- |
| 🧠 **Arquitetura Base** | VideoMAE (ViT) | Janelas espaço-temporais de 16 frames |
| 📦 **Tamanho do Modelo (INT8)** | **87,7 MB** | Redução de **73,7%** frente ao modelo FP32 original |
| 📈 **ROC-AUC (Validação)** | **~0.96 – 0.99** | Alta separabilidade entre comportamento normal e anômalo |
| 🎯 **F1-Score (Validação)** | **~0.9020** | Equilíbrio entre precisão e revocação em eventos críticos |
| 💻 **Hardware de Inferência** | **CPU (ONNX Runtime)** | Dispensa GPU dedicada em produção |

---

## ⚙️ Calibração de Threshold & Domínio de Aplicação

Durante os testes em produção, observou-se um comportamento esperado de modelos treinados em domínio de segurança (CCTV):

* **Vídeos de alta energia visual** (ex.: shows musicais, luzes estroboscópicas, cortes rápidos de câmera) apresentam forte variação espaço-temporal e tendem a gerar probabilidades intermediárias (~0.50–0.65), disparando falsos positivos com o limiar padrão (`0.50`).
* **Recomendação operacional:** Para ambientes com maior movimentação ou iluminação instável, recomenda-se elevar o **Threshold para `0.70 – 0.85`** na barra lateral e utilizar **`stride = 32`** para triagem rápida em CPU.

---

## 🚀 Como Executar

### 1. Execução Local
```bash
git clone https://github.com/eniocancian/video-transformer-anomaly-detector.git
cd video-transformer-anomaly-detector
pip install -r requirements.txt
streamlit run app.py
```

### 2. Execução com Docker
```bash
docker build -t videomae-anomaly .
docker run -p 8501:8501 videomae-anomaly
```

### 3. Testes Automatizados (`pytest`)
```bash
python -m pytest -v
```

---

## 🗂️ Estrutura do Repositório

```text
├── app.py                     # Interface Streamlit (Upload local + YouTube/URL + telemetria)
├── src/
│   └── inference.py           # Pipeline de leitura de frames, janelas de 16 frames e ONNX Runtime
├── models/
│   └── videomae_anomaly_int8.onnx  # Modelo VideoMAE quantizado para INT8 (87,7 MB)
├── tests/
│   └── test_inference.py      # Testes unitários de carga do modelo e inferência sintética
├── .github/workflows/
│   └── ci.yml                 # Pipeline de Integração Contínua (py_compile + pytest)
├── Dockerfile                 # Containerização enxuta (Python 3.11-slim + ffmpeg/OpenCV)
├── pytest.ini                 # Configuração do PYTHONPATH para execução limpa dos testes
└── requirements.txt           # Dependências do projeto
```

---

## 🛠️ Stack Tecnológica

* **Deep Learning & Otimização:** VideoMAE (Vision Transformer), ONNX, ONNX Runtime (INT8)
* **Processamento de Vídeo & Dados:** OpenCV, NumPy, Pandas, `yt-dlp`
* **Interface & Deploy:** Streamlit, Docker
* **Qualidade & MLOps:** Pytest, GitHub Actions CI
