package io.github.mitziuro.models;

import org.springframework.boot.actuate.health.Health;
import org.springframework.boot.actuate.health.HealthIndicator;
import org.springframework.stereotype.Component;

/**
 * Part of the readiness probe: the pod receives traffic only once the inference runtime in
 * the same pod (Triton, vLLM or SGLang) has loaded its model.
 */
@Component("backend")
public class BackendHealthIndicator implements HealthIndicator {
    private final Predictor predictor;

    public BackendHealthIndicator(Predictor predictor) { this.predictor = predictor; }

    @Override
    public Health health() {
        return predictor.ready() ? Health.up().build() : Health.down().withDetail("runtime", "not ready").build();
    }
}
