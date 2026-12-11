package io.github.mitziuro.models;

import jakarta.validation.Valid;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;

@RestController
public class PredictionController {
    private final Predictor predictor;
    private final String modelName;
    private final String apiKey;
    // ONNX Runtime sessions are safe for concurrent run() calls, so up to max-concurrency
    // inferences run in parallel on the GPU. Further callers wait their turn in a fair,
    // bounded queue; only when the queue is full or the wait expires do they get 429.
    private final Semaphore permits;
    private final int maxQueue;
    private final Duration queueTimeout;

    public PredictionController(Predictor predictor, @Value("${model.name}") String modelName,
                                @Value("${model.api-key:}") String apiKey,
                                @Value("${model.max-concurrency:4}") int maxConcurrency,
                                @Value("${model.max-queue:64}") int maxQueue,
                                @Value("${model.queue-timeout:30s}") Duration queueTimeout) {
        this.predictor = predictor; this.modelName = modelName; this.apiKey = apiKey;
        this.maxQueue = maxQueue; this.queueTimeout = queueTimeout;
        this.permits = new Semaphore(Math.max(1, maxConcurrency), true);
    }
    public record Instance(@Size(max = 16000) String text, @Size(max = 4000000) String audioBase64) {}
    public record Request(@NotNull @Size(min = 1, max = 1) List<@NotNull @Valid Instance> instances) {}

    @PostMapping("/v1/models/{name}:predict")
    public Map<String, Object> predict(@PathVariable String name, @Valid @RequestBody Request request,
                                        @RequestHeader(value = "X-Api-Key", defaultValue = "") String key) {
        if (!apiKey.isEmpty() && !MessageDigest.isEqual(apiKey.getBytes(StandardCharsets.UTF_8), key.getBytes(StandardCharsets.UTF_8))) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED);
        }
        if (!modelName.equals(name)) throw new ResponseStatusException(HttpStatus.NOT_FOUND, "Model not loaded here");
        Instance input = request.instances().getFirst();
        String value = predictor.expectsAudio() ? input.audioBase64() : input.text();
        if (value == null || value.isBlank()) throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Missing model input");
        acquirePermit();
        try {
            return Map.of("predictions", List.of(predictor.predict(input.text(), input.audioBase64())));
        } catch (IllegalArgumentException ex) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Invalid model input");
        } finally { permits.release(); }
    }

    private void acquirePermit() {
        if (permits.getQueueLength() >= maxQueue) throw new ResponseStatusException(HttpStatus.TOO_MANY_REQUESTS, "Model busy");
        try {
            if (!permits.tryAcquire(queueTimeout.toMillis(), TimeUnit.MILLISECONDS)) {
                throw new ResponseStatusException(HttpStatus.TOO_MANY_REQUESTS, "Model busy");
            }
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "Interrupted while waiting for the model");
        }
    }
}
