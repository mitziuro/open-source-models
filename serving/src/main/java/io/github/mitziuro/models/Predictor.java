package io.github.mitziuro.models;

import java.util.Map;

public interface Predictor extends AutoCloseable {
    Map<String, Object> predict(String text, String audioBase64);
    /** True when the model reads audioBase64 instead of text. */
    default boolean expectsAudio() { return false; }
    /** False while the inference runtime behind this server (Triton, vLLM, SGLang) is not ready. */
    default boolean ready() { return true; }
    @Override void close();
}
