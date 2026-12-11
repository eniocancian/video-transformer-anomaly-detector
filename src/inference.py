import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3, 1, 1)


class VideoAnomalyDetector:
    def __init__(self, model_path: str, num_frames: int = 16, img_size: int = 224):
        self.num_frames = num_frames
        self.img_size = img_size
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def _preprocess_clip(self, frames: list[np.ndarray]) -> np.ndarray:
        processed = [
            cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (self.img_size, self.img_size))
            for f in frames
        ]
        clip = np.array(processed, dtype=np.float32) / 255.0
        clip = np.transpose(clip, (0, 3, 1, 2))[np.newaxis, ...]
        return ((clip - MEAN) / STD).astype(np.float32)

    def predict_clip(self, frames: list[np.ndarray]) -> tuple[float, float]:
        inp = self._preprocess_clip(frames)
        t0 = time.perf_counter()
        logits = self.session.run(None, {self.input_name: inp})[0]
        latency_ms = (time.perf_counter() - t0) * 1000

        exp_l = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        prob_anomaly = float((exp_l / exp_l.sum(axis=-1, keepdims=True))[0, 1])
        return prob_anomaly, latency_ms

    def analyze_video(
        self, video_path: str, stride: int = 16, threshold: float = 0.5
    ) -> list[dict]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Não foi possível abrir o vídeo: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames_buffer, results = [], []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frames_buffer.append(frame)
            if len(frames_buffer) == self.num_frames:
                prob, latency_ms = self.predict_clip(frames_buffer)
                timestamp_sec = frame_idx / fps
                is_anomaly = prob >= threshold

                results.append(
                    {
                        "timestamp_sec": round(timestamp_sec, 2),
                        "prob_anomaly": round(prob, 4),
                        "is_anomaly": is_anomaly,
                        "latency_ms": round(latency_ms, 1),
                    }
                )
                status = "ANOMALIA" if is_anomaly else "Normal  "
                print(
                    f"[{timestamp_sec:6.2f}s] {status} | Prob: {prob:.4f} | Latência: {latency_ms:.1f} ms"
                )
                frames_buffer = frames_buffer[stride:]

            frame_idx += 1

        cap.release()
        return results


if __name__ == "__main__":
    ROOT_DIR = Path(__file__).resolve().parent.parent
    MODEL_PATH = ROOT_DIR / "models" / "videomae_anomaly_int8.onnx"
    VIDEO_PATH = ROOT_DIR / "seu_video_teste.mp4"

    detector = VideoAnomalyDetector(str(MODEL_PATH))

    if VIDEO_PATH.exists():
        timeline = detector.analyze_video(str(VIDEO_PATH), stride=16, threshold=0.5)
        anomalies = [r for r in timeline if r["is_anomaly"]]
        print(f"\nResumo: {len(anomalies)}/{len(timeline)} clipes com anomalia detectada.")
    else:
        print(f"Modelo carregado com sucesso: {MODEL_PATH.name}")
        dummy_frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(16)]
        prob, latency_ms = detector.predict_clip(dummy_frames)
        print(f"Teste sintético (16 frames) -> Prob: {prob:.4f} | Latência: {latency_ms:.1f} ms")
        print(f"Coloque um vídeo em '{VIDEO_PATH}' para testar em um arquivo real.")
