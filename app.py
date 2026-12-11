import inspect
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import yt_dlp
from huggingface_hub import hf_hub_download

from src.inference import VideoAnomalyDetector

st.set_page_config(
    page_title="VideoMAE Anomaly Detector",
    page_icon="🎥",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "videomae_anomaly_int8.onnx"


@st.cache_resource
def load_detector(model_path: str) -> VideoAnomalyDetector:
    return VideoAnomalyDetector(model_path)


def download_video_from_url(url: str, output_dir: str) -> str:
    ydl_opts = {
        "format": "b/bv",
        "outtmpl": str(Path(output_dir) / "video_url.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return ydl.prepare_filename(info)


def run_analysis(detector: VideoAnomalyDetector, video_path: str, stride: int, threshold: float, max_seconds: int):
    sig = inspect.signature(detector.analyze_video)
    kwargs = {"stride": stride, "threshold": threshold}
    if "max_seconds" in sig.parameters:
        kwargs["max_seconds"] = max_seconds
    return detector.analyze_video(video_path, **kwargs)


def render_results(timeline: list[dict], threshold: float) -> None:
    if not timeline:
        st.warning("O vídeo tem menos de 16 frames e não pôde ser analisado.")
        return

    df = pd.DataFrame(timeline)
    anomalies = df[df["is_anomaly"]]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Clipes Analisados", len(df))
    m2.metric("Anomalias Detectadas", len(anomalies))
    m3.metric("Prob. Máxima", f"{df['prob_anomaly'].max():.2%}")
    m4.metric("Latência Média", f"{df['latency_ms'].mean():.0f} ms")

    st.subheader("Probabilidade de Anomalia ao Longo do Tempo")
    chart_df = df.set_index("timestamp_sec")[["prob_anomaly"]].rename(
        columns={"prob_anomaly": "Probabilidade de Anomalia"}
    )
    chart_df["Threshold"] = threshold
    st.line_chart(chart_df)

    st.subheader("Eventos Detectados")
    if anomalies.empty:
        st.success("Nenhuma anomalia acima do limiar configurado.")
    else:
        st.dataframe(
            anomalies.rename(
                columns={
                    "timestamp_sec": "Tempo (s)",
                    "prob_anomaly": "Probabilidade",
                    "is_anomaly": "Anomalia",
                    "latency_ms": "Latência (ms)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


st.title("🎥 VideoMAE — Detecção de Anomalias em Vídeo (ONNX INT8)")
st.caption(
    "Inferência em CPU com modelo VideoMAE quantizado para INT8 (87,7 MB | redução de 73,7%)."
)

with st.sidebar:
    st.header("Parâmetros de Inferência")
    threshold = st.slider(
        "Limiar de Anomalia (Threshold)",
        min_value=0.10,
        max_value=0.95,
        value=0.70,
        step=0.05,
    )
    stride = st.select_slider(
        "Stride (frames entre janelas)",
        options=[8, 16, 32],
        value=32,
        help="Valores menores aumentam a resolução temporal, mas levam mais tempo na CPU.",
    )
    max_seconds = st.slider(
        "Duração Máxima Analisada (s)",
        min_value=10,
        max_value=120,
        value=30,
        step=10,
        help="Limita o tempo analisado para evitar travamento na CPU.",
    )
    st.divider()
    st.markdown(
        "**Benchmark (Validação)**\n"
        "- **Tamanho:** 87,7 MB (INT8)\n"
        "- **ROC-AUC:** ~0.96–0.99\n"
        "- **F1-Score:** ~0.9020"
    )

if MODEL_PATH.exists():
    resolved_model_path = str(MODEL_PATH)
else:
    with st.spinner("Baixando modelo VideoMAE ONNX INT8 do Hugging Face Hub..."):
        resolved_model_path = hf_hub_download(
            repo_id="enio-cancian/videomae-anomaly-int8",
            filename="videomae_anomaly_int8.onnx",
        )

detector = load_detector(resolved_model_path)

tab_upload, tab_url = st.tabs(["📁 Upload de Arquivo", "🔗 Colar Link (YouTube / URL)"])

with tab_upload:
    uploaded_file = st.file_uploader(
        "Envie um vídeo para análise", type=["mp4", "avi", "mov"]
    )

    if uploaded_file is not None:
        col_vid, col_info = st.columns([2, 1])
        with col_vid:
            st.video(uploaded_file)
        with col_info:
            st.info(
                f"**Arquivo:** `{uploaded_file.name}`\n\n"
                f"**Tamanho:** {uploaded_file.size / (1024 * 1024):.2f} MB"
            )
            run_upload = st.button(
                "Analisar Vídeo",
                key="btn_upload",
                type="primary",
                use_container_width=True,
            )

        if run_upload:
            suffix = Path(uploaded_file.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            try:
                with st.spinner("Processando janelas de 16 frames na CPU..."):
                    timeline = run_analysis(detector, tmp_path, stride, threshold, max_seconds)
                render_results(timeline, threshold)
            finally:
                Path(tmp_path).unlink(missing_ok=True)

with tab_url:
    video_url = st.text_input(
        st.info("ℹ️ **Nota:** O YouTube pode bloquear downloads (HTTP 403) a partir de servidores em nuvem. Caso ocorra, utilize a aba **Upload de Arquivo** ou um link direto `.mp4`.")
        "Cole o link do vídeo (YouTube, Shorts ou URL direta .mp4)",
        placeholder="https://www.youtube.com/watch?v=...",
    )
    run_url = st.button(
        "Baixar e Analisar Link",
        key="btn_url",
        type="primary",
        disabled=not video_url.strip(),
    )

    if run_url and video_url.strip():
        with tempfile.TemporaryDirectory() as tmp_dir:
            try:
                with st.spinner("Baixando vídeo da URL..."):
                    downloaded_path = download_video_from_url(video_url.strip(), tmp_dir)

                st.video(video_url.strip())

                with st.spinner("Processando janelas de 16 frames na CPU..."):
                    timeline = run_analysis(detector, downloaded_path, stride, threshold, max_seconds)
                render_results(timeline, threshold)
            except Exception as e:
                st.error(f"Não foi possível processar o link: {e}")
