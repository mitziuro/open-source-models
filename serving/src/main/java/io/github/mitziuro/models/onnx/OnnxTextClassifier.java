package io.github.mitziuro.models.onnx;

import ai.djl.huggingface.tokenizers.Encoding;
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import lombok.extern.slf4j.Slf4j;

import java.io.IOException;
import java.nio.LongBuffer;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

import static java.util.Map.entry;

/**
 * Rulează inferența pentru un model HuggingFace de clasificare de secvențe
 * (sequence-classification), exportat în ONNX prin optimum-cli, folosind
 * tokenizer-ul original (tokenizer.json) prin DJL.
 *
 * Suportă atât capul de clasificare multi-clasă (softmax, N etichete), cât și
 * capul cu o singură etichetă (sigmoid) folosit de modele gen
 * unitary/multilingual-toxic-xlm-roberta.
 */
@Slf4j
public class OnnxTextClassifier implements AutoCloseable {

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final HuggingFaceTokenizer tokenizer;
    private final Map<Integer, String> labels;

    public OnnxTextClassifier(Path modelDir) {
        try {
            this.environment = OrtEnvironment.getEnvironment();
            this.session = environment.createSession(
                    modelDir.resolve("model.onnx").toString(), OnnxSessionOptions.gpuPreferred());
            this.tokenizer = HuggingFaceTokenizer.newInstance(modelDir.resolve("tokenizer.json"),
                    Map.ofEntries(entry("truncation", "true"), entry("maxLength", "512")));
            this.labels = OnnxConfigLabels.read(modelDir.resolve("config.json"));
        } catch (OrtException | IOException e) {
            throw new IllegalStateException("Nu am putut încărca modelul ONNX din " + modelDir, e);
        }
    }

    public Map<String, Double> classify(String text) {
        Encoding encoding = tokenizer.encode(text);
        long[] inputIds = encoding.getIds();
        long[] attentionMask = encoding.getAttentionMask();
        long[] shape = {1, inputIds.length};

        try (OnnxTensor inputIdsTensor = OnnxTensor.createTensor(environment, LongBuffer.wrap(inputIds), shape);
             OnnxTensor attentionMaskTensor = OnnxTensor.createTensor(environment, LongBuffer.wrap(attentionMask), shape)) {

            Map<String, OnnxTensor> inputs = new LinkedHashMap<>();
            inputs.put("input_ids", inputIdsTensor);
            inputs.put("attention_mask", attentionMaskTensor);

            try (OrtSession.Result results = session.run(inputs)) {
                float[] logits = ((float[][]) results.get(0).getValue())[0];
                double[] probabilities = toProbabilities(logits);

                Map<String, Double> scores = new LinkedHashMap<>();
                for (int i = 0; i < probabilities.length; i++) {
                    scores.put(labels.getOrDefault(i, "label_" + i), probabilities[i]);
                }
                return scores;
            }
        } catch (OrtException e) {
            throw new IllegalStateException("Inferența ONNX a eșuat", e);
        }
    }

    /**
     * Cu un singur logit (ex: capul "toxic" al unitary/multilingual-toxic-xlm-roberta)
     * modelul e antrenat ca regresie logistică (sigmoid), NU ca softmax pe 1 clasă
     * (care ar da mereu 1.0).
     */
    private static double[] toProbabilities(float[] logits) {
        if (logits.length == 1) {
            return new double[] {sigmoid(logits[0])};
        }
        return softmax(logits);
    }

    private static double sigmoid(float x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    private static double[] softmax(float[] logits) {
        double max = Double.NEGATIVE_INFINITY;
        for (float v : logits) {
            max = Math.max(max, v);
        }
        double sum = 0;
        double[] exps = new double[logits.length];
        for (int i = 0; i < logits.length; i++) {
            exps[i] = Math.exp(logits[i] - max);
            sum += exps[i];
        }
        double[] result = new double[logits.length];
        for (int i = 0; i < logits.length; i++) {
            result[i] = exps[i] / sum;
        }
        return result;
    }

    @Override
    public void close() {
        try {
            session.close();
        } catch (OrtException e) {
            log.warn("Eroare la închiderea sesiunii ONNX", e);
        }
    }
}
