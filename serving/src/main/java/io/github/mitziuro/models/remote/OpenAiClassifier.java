package io.github.mitziuro.models.remote;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import io.github.mitziuro.models.onnx.OnnxConfigLabels;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Map;

/**
 * Text classification through vLLM or SGLang. Both tokenize with the model's own Hugging
 * Face tokenizer and are asked for raw logits, so the activation and the labels are the
 * same as with the other runtimes:
 * <ul>
 *   <li>vLLM: POST /classify with use_activation=false;</li>
 *   <li>SGLang (--is-embedding): POST /v1/embeddings, whose pooler output for a sequence
 *   classification model is the classifier's logits (identity activation).</li>
 * </ul>
 * The served model name is always "model".
 */
public final class OpenAiClassifier {
    public enum Flavor { VLLM, SGLANG }

    private static final ObjectMapper JSON = new ObjectMapper();

    private final HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
    private final Flavor flavor;
    private final URI base;
    private final Duration timeout;
    private final Map<Integer, String> labels;

    public OpenAiClassifier(Flavor flavor, String baseUrl, Duration timeout, Path modelDir) {
        this.flavor = flavor;
        this.base = URI.create(baseUrl.endsWith("/") ? baseUrl : baseUrl + "/");
        this.timeout = timeout;
        this.labels = OnnxConfigLabels.read(modelDir.resolve("config.json"));
    }

    public boolean ready() {
        try {
            HttpResponse<Void> response = http.send(HttpRequest.newBuilder(base.resolve("health"))
                    .timeout(Duration.ofSeconds(3)).GET().build(), HttpResponse.BodyHandlers.discarding());
            return response.statusCode() == 200;
        } catch (IOException e) {
            return false;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return false;
        }
    }

    public Map<String, Double> classify(String text) {
        ObjectNode request = JSON.createObjectNode().put("model", "model").put("input", text);
        String path;
        if (flavor == Flavor.VLLM) {
            path = "classify";
            request.put("use_activation", false).put("truncate_prompt_tokens", 512);
        } else {
            path = "v1/embeddings";
        }
        JsonNode result = post(path, request);
        JsonNode values = flavor == Flavor.VLLM
                ? result.path("data").path(0).path("probs")
                : result.path("data").path(0).path("embedding");
        float[] logits;
        if (values.isArray()) {
            logits = new float[values.size()];
            for (int i = 0; i < logits.length; i++) {
                logits[i] = (float) values.get(i).asDouble();
            }
        } else if (values.isNumber()) {
            logits = new float[] {(float) values.asDouble()};
        } else {
            throw new IllegalStateException("Unexpected " + flavor + " answer: " + result);
        }
        return Scores.fromLogits(logits, labels);
    }

    private JsonNode post(String path, ObjectNode body) {
        HttpRequest request = HttpRequest.newBuilder(base.resolve(path)).timeout(timeout)
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body.toString())).build();
        try {
            HttpResponse<String> response = http.send(request, HttpResponse.BodyHandlers.ofString());
            JsonNode json = JSON.readTree(response.body());
            if (response.statusCode() != 200) {
                throw new IllegalStateException(flavor + " returned " + response.statusCode() + ": " + json);
            }
            return json;
        } catch (IOException e) {
            throw new IllegalStateException(flavor + " request failed: " + e.getMessage(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Interrupted while waiting for " + flavor, e);
        }
    }
}
