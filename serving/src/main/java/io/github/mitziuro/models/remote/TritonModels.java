package io.github.mitziuro.models.remote;

import ai.djl.huggingface.tokenizers.Encoding;
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.github.mitziuro.models.onnx.OnnxConfigLabels;
import io.github.mitziuro.models.onnx.WavAudioDecoder;
import io.github.mitziuro.models.remote.TritonClient.Tensor;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * The three model types served by Triton. Tokenization, label mapping, activation, greedy
 * decoding and WAV decoding stay here, identical to the in-process ONNX classes; Triton
 * only runs the ONNX graphs. Model names in the Triton repository: "model" for the
 * classifiers, "encoder" and "decoder" for translation (the decoder returns the argmax of
 * the last position, "next_token", so no vocabulary-sized logits cross the network).
 */
public final class TritonModels {
    private TritonModels() {
    }

    static HuggingFaceTokenizer tokenizer(Path modelDir) {
        try {
            return HuggingFaceTokenizer.newInstance(modelDir.resolve("tokenizer.json"),
                    Map.of("truncation", "true", "maxLength", "512"));
        } catch (IOException e) {
            throw new IllegalStateException("Cannot read the tokenizer in " + modelDir, e);
        }
    }

    public static final class TextClassifier implements AutoCloseable {
        private final TritonClient triton;
        private final HuggingFaceTokenizer tokenizer;
        private final Map<Integer, String> labels;

        public TextClassifier(Path modelDir, TritonClient triton) {
            this.triton = triton;
            this.tokenizer = tokenizer(modelDir);
            this.labels = OnnxConfigLabels.read(modelDir.resolve("config.json"));
        }

        public Map<String, Double> classify(String text) {
            Encoding encoding = tokenizer.encode(text);
            long[] shape = {1, encoding.getIds().length};
            Map<String, Tensor> result = triton.infer("model", List.of(
                    Tensor.int64("input_ids", shape, encoding.getIds()),
                    Tensor.int64("attention_mask", shape, encoding.getAttentionMask())), List.of("logits"));
            return Scores.fromLogits(result.get("logits").floats(), labels);
        }

        @Override
        public void close() {
            tokenizer.close();
        }
    }

    public static final class AudioClassifier {
        private final TritonClient triton;
        private final Map<Integer, String> labels;

        public AudioClassifier(Path modelDir, TritonClient triton) {
            this.triton = triton;
            this.labels = OnnxConfigLabels.read(modelDir.resolve("config.json"));
        }

        public Map<String, Double> classify(byte[] wavBytes) {
            float[] samples = WavAudioDecoder.decodeMono16k(wavBytes);
            Map<String, Tensor> result = triton.infer("model",
                    List.of(Tensor.fp32("input_values", new long[] {1, samples.length}, samples)), List.of("logits"));
            return Scores.softmaxScores(result.get("logits").floats(), labels);
        }
    }

    public static final class Translator implements AutoCloseable {
        private static final int MAX_NEW_TOKENS = 64;

        private final TritonClient triton;
        private final HuggingFaceTokenizer tokenizer;
        private final long eosTokenId;
        private final long targetLanguageTokenId;

        public Translator(Path modelDir, String targetLanguageCode, TritonClient triton) {
            this.triton = triton;
            this.tokenizer = tokenizer(modelDir);
            try {
                ObjectMapper json = new ObjectMapper();
                this.eosTokenId = json.readTree(Files.readString(modelDir.resolve("config.json")))
                        .get("eos_token_id").asLong();
                this.targetLanguageTokenId = addedTokenId(
                        json.readTree(Files.readString(modelDir.resolve("tokenizer.json"))), targetLanguageCode);
            } catch (IOException e) {
                throw new IllegalStateException("Cannot read the translation model in " + modelDir, e);
            }
        }

        public String translate(String text) {
            Encoding encoding = tokenizer.encode(text);
            long[] encoderShape = {1, encoding.getIds().length};
            Tensor attentionMask = Tensor.int64("attention_mask", encoderShape, encoding.getAttentionMask());
            Tensor hidden = triton.infer("encoder", List.of(Tensor.int64("input_ids", encoderShape, encoding.getIds()),
                    attentionMask), List.of("last_hidden_state")).get("last_hidden_state");
            Tensor encoderStates = new Tensor("encoder_hidden_states", hidden.datatype(), hidden.shape(), hidden.data());
            Tensor encoderMask = new Tensor("encoder_attention_mask", "INT64", encoderShape, attentionMask.data());

            List<Long> generated = new ArrayList<>(List.of(eosTokenId, targetLanguageTokenId));
            for (int step = 0; step < MAX_NEW_TOKENS; step++) {
                long[] ids = generated.stream().mapToLong(Long::longValue).toArray();
                long next = triton.infer("decoder", List.of(Tensor.int64("input_ids", new long[] {1, ids.length}, ids),
                        encoderMask, encoderStates), List.of("next_token")).get("next_token").longs()[0];
                generated.add(next);
                if (next == eosTokenId) {
                    break;
                }
            }
            return tokenizer.decode(generated.stream().mapToLong(Long::longValue).toArray(), true).trim();
        }

        private static long addedTokenId(JsonNode tokenizerJson, String content) {
            for (JsonNode token : tokenizerJson.path("added_tokens")) {
                if (content.equals(token.path("content").asText())) {
                    return token.get("id").asLong();
                }
            }
            throw new IllegalStateException("Special token '" + content + "' not found in tokenizer.json");
        }

        @Override
        public void close() {
            tokenizer.close();
        }
    }
}
