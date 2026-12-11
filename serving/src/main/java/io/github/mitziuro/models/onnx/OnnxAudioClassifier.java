package io.github.mitziuro.models.onnx;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import lombok.extern.slf4j.Slf4j;

import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Rulează inferența pentru superb/wav2vec2-base-superb-er (fine-tuned pe IEMOCAP -
 * emotion recognition: angry/happy/neutral/sad), exportat în ONNX prin optimum-cli.
 * <p>
 * Modelul lucrează direct pe forma de undă bruta (wav2vec2 nu foloseste spectrograma) -
 * preprocessor_config.json declară {@code do_normalize=false}, deci intrarea e pur și
 * simplu float32 în [-1,1] la 16kHz mono, fără normalizare adăugată - verificat că
 * rezultatul coincide exact cu pipeline-ul HuggingFace original.
 */
@Slf4j
public class OnnxAudioClassifier implements AutoCloseable {

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final Map<Integer, String> labels;

    public OnnxAudioClassifier(Path modelDir) {
        try {
            this.environment = OrtEnvironment.getEnvironment();
            this.session = environment.createSession(
                    modelDir.resolve("model.onnx").toString(), OnnxSessionOptions.gpuPreferred());
            this.labels = OnnxConfigLabels.read(modelDir.resolve("config.json"));
        } catch (OrtException e) {
            throw new IllegalStateException("Nu am putut încărca modelul ONNX din " + modelDir, e);
        }
    }

    /** @param wavBytes fișier WAV (PCM) complet, indiferent de sample rate/nr. de canale. */
    public Map<String, Double> classify(byte[] wavBytes) {
        float[] samples = WavAudioDecoder.decodeMono16k(wavBytes);
        long[] shape = {1, samples.length};

        try (OnnxTensor inputTensor = OnnxTensor.createTensor(environment, FloatBuffer.wrap(samples), shape)) {
            try (OrtSession.Result results = session.run(Map.of("input_values", inputTensor))) {
                float[] logits = ((float[][]) results.get(0).getValue())[0];
                double[] probabilities = softmax(logits);

                Map<String, Double> scores = new LinkedHashMap<>();
                for (int i = 0; i < probabilities.length; i++) {
                    scores.put(labels.getOrDefault(i, "label_" + i), probabilities[i]);
                }
                return scores;
            }
        } catch (OrtException e) {
            throw new IllegalStateException("Inferența ONNX (audio) a eșuat", e);
        }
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
            log.warn("Eroare la închiderea sesiunii ONNX (audio)", e);
        }
    }
}
