package io.github.mitziuro.models.onnx;

import ai.djl.huggingface.tokenizers.Encoding;
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.LongBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Traducere seq2seq (encoder + decoder ONNX separate, fără cache de past-key-values -
 * la fiecare pas de generare se reface forward-ul complet al decoder-ului pe toată
 * secvența generată până acum). Mai simplu și mai robust de implementat corect decât
 * gestiunea manuală a cache-ului KV, cu prețul unei latențe mai mari per request -
 * acceptabil aici pentru că traducerea nu e pe calea critică de <100ms a micro-WAF-ului
 * clasificatoarelor (vezi README, secțiunea Limitări).
 * <p>
 * Scris special pentru NLLB (facebook/nllb-200-distilled-600M): necesită ca
 * tokenizer.json să aibă limba sursă fixată (vezi &lt;tokenizerSrcLang&gt;ron_Latn&lt;/tokenizerSrcLang&gt;
 * din configurația modelului "translation" în pom.xml), altfel modelul traduce presupunând sursa engleză.
 */
public class OnnxSeq2SeqTranslator implements AutoCloseable {

    private static final int MAX_NEW_TOKENS = 64;

    private final OrtEnvironment environment;
    private final OrtSession encoderSession;
    private final OrtSession decoderSession;
    private final HuggingFaceTokenizer tokenizer;
    private final long eosTokenId;
    private final long targetLanguageTokenId;

    public OnnxSeq2SeqTranslator(Path modelDir, String targetLanguageCode) {
        try {
            this.environment = OrtEnvironment.getEnvironment();
            this.encoderSession = environment.createSession(
                    modelDir.resolve("encoder_model.onnx").toString(), OnnxSessionOptions.gpuPreferred());
            this.decoderSession = environment.createSession(
                    modelDir.resolve("decoder_model.onnx").toString(), OnnxSessionOptions.gpuPreferred());
            this.tokenizer = HuggingFaceTokenizer.newInstance(modelDir.resolve("tokenizer.json"),
                    Map.of("truncation", "true", "maxLength", "512"));

            JsonNode config = readJson(modelDir.resolve("config.json"));
            this.eosTokenId = config.get("eos_token_id").asLong();
            this.targetLanguageTokenId = findAddedTokenId(modelDir.resolve("tokenizer.json"), targetLanguageCode);
        } catch (OrtException | IOException e) {
            throw new IllegalStateException("Nu am putut încărca modelul de traducere din " + modelDir, e);
        }
    }

    public String translate(String text) {
        try {
            Encoding encoding = tokenizer.encode(text);
            long[] inputIds = encoding.getIds();
            long[] attentionMask = encoding.getAttentionMask();
            long[] encoderShape = {1, inputIds.length};

            try (OnnxTensor encoderInputIds = OnnxTensor.createTensor(environment, LongBuffer.wrap(inputIds), encoderShape);
                 OnnxTensor encoderAttentionMask = OnnxTensor.createTensor(environment, LongBuffer.wrap(attentionMask), encoderShape)) {

                Map<String, OnnxTensor> encoderInputs = new LinkedHashMap<>();
                encoderInputs.put("input_ids", encoderInputIds);
                encoderInputs.put("attention_mask", encoderAttentionMask);

                try (OrtSession.Result encoderResult = encoderSession.run(encoderInputs)) {
                    OnnxTensor encoderHiddenStates = (OnnxTensor) encoderResult.get(0);
                    return generate(encoderHiddenStates, encoderAttentionMask);
                }
            }
        } catch (OrtException e) {
            throw new IllegalStateException("Traducerea a eșuat", e);
        }
    }

    private String generate(OnnxTensor encoderHiddenStates, OnnxTensor encoderAttentionMask) throws OrtException {
        List<Long> generated = new ArrayList<>();
        generated.add(eosTokenId);
        generated.add(targetLanguageTokenId);

        for (int step = 0; step < MAX_NEW_TOKENS; step++) {
            long[] decoderInputIds = generated.stream().mapToLong(Long::longValue).toArray();
            long[] decoderShape = {1, decoderInputIds.length};

            try (OnnxTensor decoderInputIdsTensor = OnnxTensor.createTensor(environment, LongBuffer.wrap(decoderInputIds), decoderShape)) {
                Map<String, OnnxTensor> decoderInputs = new LinkedHashMap<>();
                decoderInputs.put("input_ids", decoderInputIdsTensor);
                decoderInputs.put("encoder_attention_mask", encoderAttentionMask);
                decoderInputs.put("encoder_hidden_states", encoderHiddenStates);

                try (OrtSession.Result decoderResult = decoderSession.run(decoderInputs)) {
                    float[][][] logits = (float[][][]) decoderResult.get(0).getValue();
                    float[] lastStepLogits = logits[0][decoderInputIds.length - 1];
                    long nextToken = argmax(lastStepLogits);
                    generated.add(nextToken);
                    if (nextToken == eosTokenId) {
                        break;
                    }
                }
            }
        }

        long[] fullSequence = generated.stream().mapToLong(Long::longValue).toArray();
        return tokenizer.decode(fullSequence, true).trim();
    }

    private static long argmax(float[] logits) {
        int best = 0;
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        return best;
    }

    private static long findAddedTokenId(Path tokenizerJsonPath, String content) throws IOException {
        JsonNode root = readJson(tokenizerJsonPath);
        JsonNode addedTokens = root.get("added_tokens");
        if (addedTokens != null) {
            for (JsonNode token : addedTokens) {
                if (content.equals(token.path("content").asText())) {
                    return token.get("id").asLong();
                }
            }
        }
        throw new IllegalStateException("Nu am găsit tokenul special '" + content + "' în " + tokenizerJsonPath);
    }

    private static JsonNode readJson(Path path) throws IOException {
        return new ObjectMapper().readTree(Files.readString(path));
    }

    @Override
    public void close() {
        try {
            encoderSession.close();
            decoderSession.close();
        } catch (OrtException e) {
            // ignorăm - modelul e oricum eliberat la shutdown-ul JVM
        }
    }
}
