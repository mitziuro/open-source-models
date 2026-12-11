package io.github.mitziuro.models.onnx;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.TreeMap;

/** Citește maparea id2label din config.json - comună clasificatoarelor de text și audio. */
public final class OnnxConfigLabels {

    private OnnxConfigLabels() {
    }

    public static Map<Integer, String> read(Path configPath) {
        try {
            JsonNode root = new ObjectMapper().readTree(Files.readString(configPath));
            JsonNode id2label = root.get("id2label");
            Map<Integer, String> result = new TreeMap<>();
            if (id2label != null) {
                id2label.fields().forEachRemaining(entry ->
                        result.put(Integer.parseInt(entry.getKey()), entry.getValue().asText()));
            }
            return result;
        } catch (IOException e) {
            throw new IllegalStateException("Nu am putut citi config.json din " + configPath, e);
        }
    }
}
