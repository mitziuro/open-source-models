package io.github.mitziuro.models.onnx;

import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import javax.sound.sampled.UnsupportedAudioFileException;
import java.io.ByteArrayInputStream;
import java.io.IOException;

/**
 * Decodează un WAV (PCM semnat, orice sample rate/nr. de canale) în mono float32 @16kHz,
 * formatul cerut de superb/wav2vec2-base-superb-er (vezi {@link OnnxAudioClassifier}).
 * <p>
 * Doar WAV PCM - fără mp3/m4a/webm (nu există un decodor audio generic în JDK standard;
 * pentru alte formate ar fi nevoie de o bibliotecă nativă/ffmpeg, ca la modelul de
 * traducere, unde am ales să nu adăugăm o dependență externă în lanțul critic).
 * Resample-ul e prin interpolare liniară - suficient de precis pentru clasificare de
 * emoție (nu pentru procesare audio de calitate studio).
 */
public final class WavAudioDecoder {

    static final int TARGET_SAMPLE_RATE = 16000;

    private WavAudioDecoder() {
    }

    public static float[] decodeMono16k(byte[] wavBytes) {
        try (AudioInputStream in = AudioSystem.getAudioInputStream(new ByteArrayInputStream(wavBytes))) {
            AudioFormat format = in.getFormat();
            byte[] raw = in.readAllBytes();
            float[] mono = toMonoFloatSamples(raw, format);

            if (Math.round(format.getSampleRate()) == TARGET_SAMPLE_RATE) {
                return mono;
            }
            return resampleLinear(mono, format.getSampleRate(), TARGET_SAMPLE_RATE);
        } catch (UnsupportedAudioFileException | IOException e) {
            throw new IllegalArgumentException(
                    "Fișier audio invalid sau format neacceptat (se așteaptă WAV PCM)", e);
        }
    }

    private static float[] toMonoFloatSamples(byte[] raw, AudioFormat format) {
        int bytesPerSample = format.getSampleSizeInBits() / 8;
        int channels = format.getChannels();
        boolean bigEndian = format.isBigEndian();
        int frameSize = bytesPerSample * channels;
        int frameCount = raw.length / frameSize;
        double maxValue = Math.pow(2, format.getSampleSizeInBits() - 1);

        float[] samples = new float[frameCount];
        for (int frame = 0; frame < frameCount; frame++) {
            double sum = 0;
            for (int channel = 0; channel < channels; channel++) {
                int offset = frame * frameSize + channel * bytesPerSample;
                sum += readSignedSample(raw, offset, bytesPerSample, bigEndian) / maxValue;
            }
            samples[frame] = (float) (sum / channels);
        }
        return samples;
    }

    private static long readSignedSample(byte[] raw, int offset, int bytesPerSample, boolean bigEndian) {
        long value = 0;
        for (int i = 0; i < bytesPerSample; i++) {
            int byteIndex = bigEndian ? offset + i : offset + (bytesPerSample - 1 - i);
            value = (value << 8) | (raw[byteIndex] & 0xFF);
        }
        long signBit = 1L << (bytesPerSample * 8 - 1);
        if ((value & signBit) != 0) {
            value -= signBit << 1;
        }
        return value;
    }

    private static float[] resampleLinear(float[] input, float fromRate, int toRate) {
        if (input.length < 2) {
            return input;
        }
        int outputLength = (int) Math.round(input.length * (toRate / (double) fromRate));
        float[] output = new float[outputLength];
        double ratio = (input.length - 1) / (double) Math.max(outputLength - 1, 1);

        for (int i = 0; i < outputLength; i++) {
            double sourceIndex = i * ratio;
            int lower = (int) Math.floor(sourceIndex);
            int upper = Math.min(lower + 1, input.length - 1);
            double fraction = sourceIndex - lower;
            output[i] = (float) (input[lower] * (1 - fraction) + input[upper] * fraction);
        }
        return output;
    }
}
