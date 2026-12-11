package io.github.mitziuro.models.remote;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import io.github.mitziuro.models.remote.TritonClient.Tensor;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

class TritonClientTest {
    private HttpServer server;

    @AfterEach void stop() { if (server != null) server.stop(0); }

    /** A fake Triton that echoes the int64 input back as an FP32 "logits" output, in binary. */
    private String fakeTriton(AtomicReference<JsonNode> seenHeader, int status) throws IOException {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/v2/health/ready", exchange -> { exchange.sendResponseHeaders(200, -1); exchange.close(); });
        server.createContext("/v2/models/model/infer", exchange -> {
            byte[] body = exchange.getRequestBody().readAllBytes();
            int headerLength = Integer.parseInt(exchange.getRequestHeaders().getFirst("Inference-Header-Content-Length"));
            JsonNode header = new ObjectMapper().readTree(new String(body, 0, headerLength, StandardCharsets.UTF_8));
            seenHeader.set(header);
            long[] ids = new long[(body.length - headerLength) / 8];
            ByteBuffer.wrap(body, headerLength, body.length - headerLength).order(ByteOrder.LITTLE_ENDIAN).asLongBuffer().get(ids);
            if (status != 200) {
                byte[] error = "{\"error\":\"model not ready\"}".getBytes(StandardCharsets.UTF_8);
                exchange.sendResponseHeaders(status, error.length);
                exchange.getResponseBody().write(error);
                exchange.close();
                return;
            }
            ByteBuffer data = ByteBuffer.allocate(ids.length * 4).order(ByteOrder.LITTLE_ENDIAN);
            for (long id : ids) data.putFloat(id);
            byte[] json = ("{\"outputs\":[{\"name\":\"logits\",\"datatype\":\"FP32\",\"shape\":[1," + ids.length
                    + "],\"parameters\":{\"binary_data_size\":" + ids.length * 4 + "}}]}").getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Inference-Header-Content-Length", Integer.toString(json.length));
            exchange.sendResponseHeaders(200, json.length + data.capacity());
            exchange.getResponseBody().write(json);
            exchange.getResponseBody().write(data.array());
            exchange.close();
        });
        server.start();
        return "http://127.0.0.1:" + server.getAddress().getPort();
    }

    @Test void sendsBinaryTensorsAndReadsBinaryOutputs() throws IOException {
        AtomicReference<JsonNode> header = new AtomicReference<>();
        TritonClient client = new TritonClient(fakeTriton(header, 200), Duration.ofSeconds(5));
        assertTrue(client.ready());
        Map<String, Tensor> result = client.infer("model",
                List.of(Tensor.int64("input_ids", new long[] {1, 3}, new long[] {7, 8, 9})), List.of("logits"));
        assertEquals("INT64", header.get().path("inputs").path(0).path("datatype").asText());
        assertEquals(24, header.get().path("inputs").path(0).path("parameters").path("binary_data_size").asInt());
        assertTrue(header.get().path("outputs").path(0).path("parameters").path("binary_data").asBoolean());
        assertArrayEquals(new float[] {7, 8, 9}, result.get("logits").floats());
        assertArrayEquals(new long[] {1, 3}, result.get("logits").shape());
    }

    @Test void reportsTritonErrors() throws IOException {
        TritonClient client = new TritonClient(fakeTriton(new AtomicReference<>(), 400), Duration.ofSeconds(5));
        IllegalStateException error = assertThrows(IllegalStateException.class, () -> client.infer("model",
                List.of(Tensor.int64("input_ids", new long[] {1, 1}, new long[] {1})), List.of("logits")));
        assertTrue(error.getMessage().contains("model not ready"), error.getMessage());
    }

    @Test void notReadyWhenNothingListens() {
        assertFalse(new TritonClient("http://127.0.0.1:1", Duration.ofSeconds(1)).ready());
    }

    @Test void scoresMatchTheInProcessClassifiers() {
        Map<Integer, String> labels = Map.of(0, "toxic");
        assertEquals(1 / (1 + Math.exp(2.0)), Scores.fromLogits(new float[] {-2f}, labels).get("toxic"), 1e-12);
        double[] softmax = Scores.softmax(new float[] {1f, 2f, 3f});
        assertEquals(1.0, Arrays.stream(softmax).sum(), 1e-12);
        assertTrue(softmax[2] > softmax[1] && softmax[1] > softmax[0]);
        assertEquals("label_1", Scores.fromLogits(new float[] {0f, 1f}, Map.of(0, "a")).keySet().toArray()[1]);
    }
}
