package io.github.mitziuro.models.onnx;

import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import lombok.extern.slf4j.Slf4j;

/**
 * Creează opțiuni de sesiune ONNX cu execuție pe GPU (CUDA, device 0) când e disponibilă,
 * cu fallback automat pe CPU dacă driverul/CUDA nu sunt prezente (ex. rulare locală pe
 * o mașină fără placă NVIDIA) - fiecare model rulează oricum corect, doar mai încet.
 */
@Slf4j
final class OnnxSessionOptions {

    private OnnxSessionOptions() {
    }

    static OrtSession.SessionOptions gpuPreferred() {
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        try {
            options.setIntraOpNumThreads(Integer.parseInt(System.getenv().getOrDefault("ONNX_THREADS", "2")));
            options.addCUDA(0);
            log.info("CUDA execution provider activat (GPU device 0)");
        } catch (OrtException e) {
            if (Boolean.parseBoolean(System.getenv().getOrDefault("GPU_REQUIRED", "false"))) {
                throw new IllegalStateException("CUDA is required; refusing CPU fallback", e);
            }
            log.warn("CUDA indisponibil, se rulează pe CPU: {}", e.getMessage());
        }
        return options;
    }
}
