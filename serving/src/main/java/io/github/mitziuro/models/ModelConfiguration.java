package io.github.mitziuro.models;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import io.github.mitziuro.models.onnx.OnnxAudioClassifier;
import io.github.mitziuro.models.onnx.OnnxSeq2SeqTranslator;
import io.github.mitziuro.models.onnx.OnnxTextClassifier;
import io.github.mitziuro.models.remote.OpenAiClassifier;
import io.github.mitziuro.models.remote.TritonClient;
import io.github.mitziuro.models.remote.TritonModels;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Base64;
import java.util.Map;

@Configuration
public class ModelConfiguration {
    /**
     * The predictor is chosen by model.type (what the model does) and model.backend (where
     * the graph runs): "onnx" runs ONNX Runtime in this process; "triton", "vllm" and
     * "sglang" call the runtime in the same pod at model.backend-url. This server keeps the
     * v1 contract, tokenization and post-processing in every case.
     */
    @Bean(destroyMethod = "close")
    Predictor predictor(@Value("${model.name}") String name, @Value("${model.type}") String type,
                        @Value("${model.path}") Path path,
                        @Value("${model.target-language}") String targetLanguage,
                        @Value("${model.backend:onnx}") String backend,
                        @Value("${model.backend-url:http://127.0.0.1:8000}") String backendUrl,
                        @Value("${model.backend-timeout:60s}") Duration timeout) {
        return switch (backend) {
            case "onnx" -> onnx(name, type, path, targetLanguage);
            case "triton" -> triton(name, type, path, targetLanguage, new TritonClient(backendUrl, timeout));
            case "vllm", "sglang" -> {
                if (!type.equals("text-classification")) {
                    throw new IllegalArgumentException("Model " + name + " (" + type + ") cannot run on " + backend
                            + ": vLLM and SGLang serve text-classification only; use triton or onnx");
                }
                var model = new OpenAiClassifier(backend.equals("vllm") ? OpenAiClassifier.Flavor.VLLM
                        : OpenAiClassifier.Flavor.SGLANG, backendUrl, timeout, path);
                yield new Predictor() {
                    public Map<String, Object> predict(String text, String audio) { return Map.of("scores", model.classify(text)); }
                    public boolean ready() { return model.ready(); }
                    public void close() { }
                };
            }
            default -> throw new IllegalArgumentException("Unknown model.backend '" + backend
                    + "'; expected onnx, triton, vllm or sglang");
        };
    }

    private static Predictor onnx(String name, String type, Path path, String targetLanguage) {
        return switch (type) {
            case "text-classification" -> {
                var model = new OnnxTextClassifier(path);
                yield new Predictor() {
                    public Map<String, Object> predict(String text, String audio) { return Map.of("scores", model.classify(text)); }
                    public void close() { model.close(); }
                };
            }
            case "translation" -> {
                var model = new OnnxSeq2SeqTranslator(path, targetLanguage);
                yield new Predictor() {
                    public Map<String, Object> predict(String text, String audio) { return Map.of("translatedText", model.translate(text)); }
                    public void close() { model.close(); }
                };
            }
            case "audio-classification" -> {
                var model = new OnnxAudioClassifier(path);
                yield new Predictor() {
                    public Map<String, Object> predict(String text, String audio) { return Map.of("scores", model.classify(Base64.getDecoder().decode(audio))); }
                    public boolean expectsAudio() { return true; }
                    public void close() { model.close(); }
                };
            }
            default -> throw unknownType(name, type);
        };
    }

    private static Predictor triton(String name, String type, Path path, String targetLanguage, TritonClient triton) {
        return switch (type) {
            case "text-classification" -> {
                var model = new TritonModels.TextClassifier(path, triton);
                yield new Predictor() {
                    public Map<String, Object> predict(String text, String audio) { return Map.of("scores", model.classify(text)); }
                    public boolean ready() { return triton.ready(); }
                    public void close() { model.close(); }
                };
            }
            case "translation" -> {
                var model = new TritonModels.Translator(path, targetLanguage, triton);
                yield new Predictor() {
                    public Map<String, Object> predict(String text, String audio) { return Map.of("translatedText", model.translate(text)); }
                    public boolean ready() { return triton.ready(); }
                    public void close() { model.close(); }
                };
            }
            case "audio-classification" -> {
                var model = new TritonModels.AudioClassifier(path, triton);
                yield new Predictor() {
                    public Map<String, Object> predict(String text, String audio) { return Map.of("scores", model.classify(Base64.getDecoder().decode(audio))); }
                    public boolean expectsAudio() { return true; }
                    public boolean ready() { return triton.ready(); }
                    public void close() { }
                };
            }
            default -> throw unknownType(name, type);
        };
    }

    private static IllegalArgumentException unknownType(String name, String type) {
        return new IllegalArgumentException("Unknown model type '" + type + "' for model " + name
                + "; expected text-classification, translation or audio-classification");
    }
}
