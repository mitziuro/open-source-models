package io.github.mitziuro.models;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.boot.test.mock.mockito.MockBean;
import org.springframework.test.web.servlet.MockMvc;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.stream.IntStream;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.Mockito.*;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

@WebMvcTest(value = PredictionController.class, properties = {"model.name=toxic_multilingual", "model.api-key=test-key", "model.max-concurrency=2"})
class PredictionControllerTest {
    @Autowired MockMvc mvc;
    @MockBean Predictor predictor;
    @Test void servesOriginalScoresThroughV1Contract() throws Exception {
        when(predictor.predict("Bună", null)).thenReturn(Map.of("scores", Map.of("toxic", 0.05)));
        mvc.perform(post("/v1/models/toxic_multilingual:predict").header("X-Api-Key", "test-key")
                .contentType("application/json").content("{\"instances\":[{\"text\":\"Bună\"}]}"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.predictions[0].scores.toxic").value(0.05));
    }
    @Test void audioModelsReadAudioInsteadOfText() throws Exception {
        when(predictor.expectsAudio()).thenReturn(true);
        when(predictor.predict(null, "UklGRg==")).thenReturn(Map.of("scores", Map.of("neu", 0.9)));
        mvc.perform(post("/v1/models/toxic_multilingual:predict").header("X-Api-Key", "test-key")
                .contentType("application/json").content("{\"instances\":[{\"audioBase64\":\"UklGRg==\"}]}"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.predictions[0].scores.neu").value(0.9));
        mvc.perform(post("/v1/models/toxic_multilingual:predict").header("X-Api-Key", "test-key")
                .contentType("application/json").content("{\"instances\":[{\"text\":\"Bună\"}]}"))
                .andExpect(status().isBadRequest());
    }
    @Test void rejectsMissingKeyAndDoesNotRunModel() throws Exception {
        mvc.perform(post("/v1/models/toxic_multilingual:predict").contentType("application/json")
                .content("{\"instances\":[{\"text\":\"Bună\"}]}"))
                .andExpect(status().isUnauthorized());
        verifyNoInteractions(predictor);
    }
    @Test void validatesModelNameAndBatchSize() throws Exception {
        mvc.perform(post("/v1/models/translation:predict").header("X-Api-Key", "test-key")
                .contentType("application/json").content("{\"instances\":[{\"text\":\"Bună\"}]}"))
                .andExpect(status().isNotFound());
        mvc.perform(post("/v1/models/toxic_multilingual:predict").header("X-Api-Key", "test-key")
                .contentType("application/json").content("{\"instances\":[]}"))
                .andExpect(status().isBadRequest());
        verifyNoInteractions(predictor);
    }
    @Test void concurrentRequestsQueueInsteadOfBeingRejected() throws Exception {
        AtomicInteger running = new AtomicInteger(), peak = new AtomicInteger();
        when(predictor.predict("Bună", null)).thenAnswer(call -> {
            peak.accumulateAndGet(running.incrementAndGet(), Math::max);
            Thread.sleep(50);
            running.decrementAndGet();
            return Map.of("scores", Map.of("toxic", 0.05));
        });
        try (var pool = Executors.newFixedThreadPool(8)) {
            var calls = IntStream.range(0, 8).mapToObj(i -> (Future<Integer>) pool.submit(() ->
                    mvc.perform(post("/v1/models/toxic_multilingual:predict").header("X-Api-Key", "test-key")
                            .contentType("application/json").content("{\"instances\":[{\"text\":\"Bună\"}]}"))
                            .andReturn().getResponse().getStatus())).toList();
            for (var call : calls) assertEquals(200, call.get());
        }
        verify(predictor, times(8)).predict("Bună", null);
        assertEquals(2, peak.get(), "runs in parallel up to max-concurrency, never above it");
    }
}
