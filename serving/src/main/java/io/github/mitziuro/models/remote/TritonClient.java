package io.github.mitziuro.models.remote;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Minimal client for the Triton / KServe v2 HTTP protocol with the binary tensor extension:
 * tensors travel as raw little-endian bytes after a JSON header, so large inputs such as
 * audio or encoder states are not turned into JSON numbers.
 */
public final class TritonClient {

    public record Tensor(String name, String datatype, long[] shape, byte[] data) {
        public static Tensor int64(String name, long[] shape, long[] values) {
            ByteBuffer buffer = ByteBuffer.allocate(values.length * Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);
            buffer.asLongBuffer().put(values);
            return new Tensor(name, "INT64", shape, buffer.array());
        }

        public static Tensor fp32(String name, long[] shape, float[] values) {
            ByteBuffer buffer = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
            buffer.asFloatBuffer().put(values);
            return new Tensor(name, "FP32", shape, buffer.array());
        }

        public long[] longs() {
            long[] values = new long[data.length / Long.BYTES];
            ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN).asLongBuffer().get(values);
            return values;
        }

        public float[] floats() {
            float[] values = new float[data.length / Float.BYTES];
            ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(values);
            return values;
        }
    }

    private static final String HEADER_LENGTH = "Inference-Header-Content-Length";
    private static final ObjectMapper JSON = new ObjectMapper();

    private final HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
    private final URI base;
    private final Duration timeout;

    public TritonClient(String baseUrl, Duration timeout) {
        this.base = URI.create(baseUrl.endsWith("/") ? baseUrl : baseUrl + "/");
        this.timeout = timeout;
    }

    /** True once the server and all its models are ready. */
    public boolean ready() {
        try {
            HttpResponse<Void> response = http.send(HttpRequest.newBuilder(base.resolve("v2/health/ready"))
                    .timeout(Duration.ofSeconds(3)).GET().build(), HttpResponse.BodyHandlers.discarding());
            return response.statusCode() == 200;
        } catch (IOException e) {
            return false;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return false;
        }
    }

    public Map<String, Tensor> infer(String model, List<Tensor> inputs, List<String> outputs) {
        ObjectNode header = JSON.createObjectNode();
        ArrayNode inputNodes = header.putArray("inputs");
        ByteArrayOutputStream body = new ByteArrayOutputStream();
        for (Tensor input : inputs) {
            ObjectNode node = inputNodes.addObject();
            node.put("name", input.name()).put("datatype", input.datatype());
            ArrayNode shape = node.putArray("shape");
            for (long dimension : input.shape()) {
                shape.add(dimension);
            }
            node.putObject("parameters").put("binary_data_size", input.data().length);
        }
        ArrayNode outputNodes = header.putArray("outputs");
        for (String output : outputs) {
            outputNodes.addObject().put("name", output).putObject("parameters").put("binary_data", true);
        }
        byte[] json = header.toString().getBytes(StandardCharsets.UTF_8);
        body.writeBytes(json);
        for (Tensor input : inputs) {
            body.writeBytes(input.data());
        }

        HttpRequest request = HttpRequest.newBuilder(base.resolve("v2/models/" + model + "/infer"))
                .timeout(timeout)
                .header("Content-Type", "application/octet-stream")
                .header(HEADER_LENGTH, Integer.toString(json.length))
                .POST(HttpRequest.BodyPublishers.ofByteArray(body.toByteArray()))
                .build();
        try {
            HttpResponse<byte[]> response = http.send(request, HttpResponse.BodyHandlers.ofByteArray());
            byte[] bytes = response.body();
            int headerLength = response.headers().firstValue(HEADER_LENGTH).map(Integer::parseInt).orElse(bytes.length);
            JsonNode result = JSON.readTree(new String(bytes, 0, headerLength, StandardCharsets.UTF_8));
            if (response.statusCode() != 200) {
                throw new IllegalStateException("Triton " + model + " returned " + response.statusCode()
                        + ": " + result.path("error").asText(result.toString()));
            }
            Map<String, Tensor> tensors = new LinkedHashMap<>();
            int offset = headerLength;
            for (JsonNode output : result.path("outputs")) {
                int size = output.path("parameters").path("binary_data_size").asInt();
                byte[] data = new byte[size];
                System.arraycopy(bytes, offset, data, 0, size);
                offset += size;
                long[] shape = JSON.convertValue(output.path("shape"), long[].class);
                tensors.put(output.path("name").asText(), new Tensor(output.path("name").asText(),
                        output.path("datatype").asText(), shape, data));
            }
            return tensors;
        } catch (IOException e) {
            throw new IllegalStateException("Triton request to " + model + " failed: " + e.getMessage(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Interrupted while waiting for Triton", e);
        }
    }
}
