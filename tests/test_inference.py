from pathlib import Path
import numpy as np
import pytest

from src.inference import VideoAnomalyDetector

from huggingface_hub import hf_hub_download

MODEL_PATH = Path("models/videomae_anomaly_int8.onnx")
if not MODEL_PATH.exists():
    MODEL_PATH = Path(
        hf_hub_download(
            repo_id="enio-cancian/videomae-anomaly-int8",
            filename="videomae_anomaly_int8.onnx",
        )
    )


def test_model_file_exists():
    assert MODEL_PATH.exists(), f"Modelo ONNX não encontrado em {MODEL_PATH}"


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Modelo ONNX ausente no ambiente")
def test_detector_loads_and_predicts_dummy_clip():
    detector = VideoAnomalyDetector(str(MODEL_PATH))
    dummy_frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(16)]
    result = detector.predict_clip(dummy_frames)

    if isinstance(result, tuple):
        prob = float(result[0])
        assert 0.0 <= prob <= 1.0
        if len(result) > 1:
            assert float(result[1]) >= 0.0
    else:
        assert 0.0 <= float(result) <= 1.0

