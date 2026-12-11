package io.github.mitziuro.models.remote;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Turns classifier logits into the scores of the v1 contract, exactly like the in-process
 * ONNX classifiers: one logit means a logistic head (sigmoid), several mean softmax.
 * Every runtime returns raw logits, so the scores do not depend on the runtime.
 */
public final class Scores {
    private Scores() {
    }

    public static Map<String, Double> fromLogits(float[] logits, Map<Integer, String> labels) {
        double[] probabilities = logits.length == 1
                ? new double[] {1.0 / (1.0 + Math.exp(-logits[0]))}
                : softmax(logits);
        Map<String, Double> scores = new LinkedHashMap<>();
        for (int i = 0; i < probabilities.length; i++) {
            scores.put(labels.getOrDefault(i, "label_" + i), probabilities[i]);
        }
        return scores;
    }

    /** Audio heads are always multi-class. */
    public static Map<String, Double> softmaxScores(float[] logits, Map<Integer, String> labels) {
        double[] probabilities = softmax(logits);
        Map<String, Double> scores = new LinkedHashMap<>();
        for (int i = 0; i < probabilities.length; i++) {
            scores.put(labels.getOrDefault(i, "label_" + i), probabilities[i]);
        }
        return scores;
    }

    static double[] softmax(float[] logits) {
        double max = Double.NEGATIVE_INFINITY;
        for (float value : logits) {
            max = Math.max(max, value);
        }
        double sum = 0;
        double[] exps = new double[logits.length];
        for (int i = 0; i < logits.length; i++) {
            exps[i] = Math.exp(logits[i] - max);
            sum += exps[i];
        }
        for (int i = 0; i < logits.length; i++) {
            exps[i] /= sum;
        }
        return exps;
    }
}
