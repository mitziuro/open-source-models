package io.github.mitziuro.models;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import io.github.mitziuro.models.onnx.OnnxAudioClassifier;
import io.github.mitziuro.models.onnx.OnnxSeq2SeqTranslator;
import io.github.mitziuro.models.onnx.OnnxTextClassifier;
import java.nio.file.Path;
import java.util.Base64;
import java.util.Map;

@Configuration
public class ModelConfiguration {
    /**
     * The predictor is chosen by model.type, not by the model's name, so a new model of an
     * existing type is added from models.json alone, without touching this code.
     */
    @Bean(destroyMethod = "close")
    Predictor predictor(@Value("${model.name}") String name, @Value("${model.type}") String type,
                        @Value("${model.path}") Path path,
                        @Value("${model.target-language}") String targetLanguage) {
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
            default -> throw new IllegalArgumentException("Unknown model type '" + type + "' for model " + name
                    + "; expected text-classification, translation or audio-classification");
        };
    }
}
