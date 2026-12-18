// SpeakSense - Live Embedded Speech Classification
// Hardware: XIAO ESP32-S3 Sense
// Author: Tiranke Kaba | NYIT | EENG 860
// Records triggered eight-second clips and classifies them locally.

#include <ESP_I2S.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "esp_heap_caps.h"
#include <math.h>
#include <string.h>
#include "speaksense_model.h"
#include "speaksense_mel_filters.h"

// 1. System configuration

constexpr int MIC_CLK = 42;
constexpr int MIC_DATA = 41;
constexpr int SAMPLE_RATE = 16000;
constexpr int AUDIO_SAMPLES = 128000;

constexpr int FFT_SIZE = 512;
constexpr int WINDOW_SIZE = 400;
constexpr int HOP_SIZE = 160;
constexpr int MEL_BANDS = 40;
constexpr int TIME_FRAMES = 801;
constexpr int FFT_BINS = 257;
constexpr int INPUT_SIZE = 32040;

constexpr int ARENA_SIZE = 2 * 1024 * 1024;
constexpr float THRESHOLD = 0.10f;
constexpr float PI_VALUE = 3.14159265358979323846f;
constexpr float MIN_POWER = 1e-10f;

// 2. Microphone and memory buffers

I2SClass I2S;

int16_t* audio_buffer = nullptr;
float* mel_spectrogram = nullptr;
uint8_t* tensor_arena = nullptr;

// Small FFT buffers in internal RAM
float fft_real[FFT_SIZE];
float fft_imag[FFT_SIZE];
float power_spectrum[FFT_BINS];
float hann_window[WINDOW_SIZE];

// 3. TensorFlow Lite Micro objects

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

static tflite::AllOpsResolver resolver;

// Stop execution following a critical error
void stopProgram() {
    while (true) {
        delay(1000);
    }
}

// 4. Allocate large buffers in PSRAM

void allocateMemory() {

    audio_buffer = (int16_t*)heap_caps_malloc(
        AUDIO_SAMPLES * sizeof(int16_t),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
    );

    mel_spectrogram = (float*)heap_caps_malloc(
        INPUT_SIZE * sizeof(float),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
    );

    tensor_arena = (uint8_t*)heap_caps_aligned_alloc(
        16,
        ARENA_SIZE,
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
    );

    if (!audio_buffer || !mel_spectrogram || !tensor_arena) {
        Serial.println("Memory allocation failed!");
        stopProgram();
    }

    Serial.println("PSRAM allocation successful");
}

// 5. Generate periodic Hann window

void initializeHannWindow() {

    for (int n = 0; n < WINDOW_SIZE; n++) {

        hann_window[n] = 0.5f - 0.5f * cosf(
            2.0f * PI_VALUE * n / WINDOW_SIZE
        );
    }
}

// 6. Record eight seconds of live audio

bool recordAudio() {

    // Start a fresh microphone capture
    I2S.setPinsPdmRx(MIC_CLK, MIC_DATA);

    if (!I2S.begin(
        I2S_MODE_PDM_RX,
        SAMPLE_RATE,
        I2S_DATA_BIT_WIDTH_16BIT,
        I2S_SLOT_MODE_MONO
    )) {
        Serial.println("Microphone initialization failed!");
        return false;
    }

    Serial.println();
    Serial.println("Recording... Speak now!");

    int recorded = 0;
    unsigned long start = millis();

    while (recorded < AUDIO_SAMPLES) {

        int remaining = AUDIO_SAMPLES - recorded;
        int chunk = remaining > 1024 ? 1024 : remaining;

        size_t bytesRead = I2S.readBytes(
            (char*)(audio_buffer + recorded),
            chunk * sizeof(int16_t)
        );

        recorded += bytesRead / sizeof(int16_t);

        if (millis() - start > 15000) {
            Serial.println("Recording timeout!");
            I2S.end();
            return false;
        }
    }

    I2S.end();

    Serial.println("Recording complete");

    Serial.print("Samples recorded: ");
    Serial.println(recorded);

    Serial.print("Recording time: ");
    Serial.print(millis() - start);
    Serial.println(" ms");

    // Calculate microphone RMS signal level
    double sum = 0.0;

    for (int i = 0; i < AUDIO_SAMPLES; i++) {
        double sample = audio_buffer[i];
        sum += sample * sample;
    }

    Serial.print("Audio RMS: ");
    Serial.println(sqrt(sum / AUDIO_SAMPLES), 2);

    return true;
}

// 7. Radix-2 Fast Fourier Transform

void computeFFT() {

    // Bit-reversal permutation
    int j = 0;

    for (int i = 1; i < FFT_SIZE; i++) {

        int bit = FFT_SIZE >> 1;

        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }

        j ^= bit;

        if (i < j) {

            float temp = fft_real[i];
            fft_real[i] = fft_real[j];
            fft_real[j] = temp;

            temp = fft_imag[i];
            fft_imag[i] = fft_imag[j];
            fft_imag[j] = temp;
        }
    }

    // FFT butterfly operations
    for (int len = 2; len <= FFT_SIZE; len <<= 1) {

        float angle = -2.0f * PI_VALUE / len;
        float wr_step = cosf(angle);
        float wi_step = sinf(angle);

        for (int i = 0; i < FFT_SIZE; i += len) {

            float wr = 1.0f;
            float wi = 0.0f;

            for (int k = 0; k < len / 2; k++) {

                int u = i + k;
                int v = u + len / 2;

                float vr = fft_real[v] * wr
                         - fft_imag[v] * wi;

                float vi = fft_real[v] * wi
                         + fft_imag[v] * wr;

                fft_real[v] = fft_real[u] - vr;
                fft_imag[v] = fft_imag[u] - vi;

                fft_real[u] += vr;
                fft_imag[u] += vi;

                float next_wr = wr * wr_step
                              - wi * wi_step;

                wi = wr * wi_step + wi * wr_step;
                wr = next_wr;
            }
        }
    }
}

// 8. Extract Log-Mel spectrogram

void extractFeatures() {

    Serial.println("Extracting Log-Mel features...");

    unsigned long start = micros();

    float maximum_power = MIN_POWER;

    const int offset = (FFT_SIZE - WINDOW_SIZE) / 2;

    for (int frame = 0; frame < TIME_FRAMES; frame++) {

        memset(fft_real, 0, sizeof(fft_real));
        memset(fft_imag, 0, sizeof(fft_imag));

        // Match Librosa centered zero padding
        int frame_start = frame * HOP_SIZE - FFT_SIZE / 2;

        // Apply Hann window to audio samples
        for (int n = 0; n < WINDOW_SIZE; n++) {

            int fft_index = n + offset;
            int audio_index = frame_start + fft_index;

            float sample = 0.0f;

            if (audio_index >= 0 &&
                audio_index < AUDIO_SAMPLES) {

                sample = audio_buffer[audio_index] / 32768.0f;
            }

            fft_real[fft_index] = sample * hann_window[n];
        }

        computeFFT();

        // Calculate frequency-domain power
        for (int bin = 0; bin < FFT_BINS; bin++) {

            power_spectrum[bin] =
                fft_real[bin] * fft_real[bin] +
                fft_imag[bin] * fft_imag[bin];
        }

        // Apply exported Librosa Mel filter coefficients
        for (int mel = 0; mel < MEL_BANDS; mel++) {

            float power = 0.0f;

            for (int bin = 0; bin < FFT_BINS; bin++) {

                power += mel_filters[mel][bin]
                       * power_spectrum[bin];
            }

            int index = mel * TIME_FRAMES + frame;

            mel_spectrogram[index] = power;

            if (power > maximum_power) {
                maximum_power = power;
            }
        }

        if (frame % 16 == 0) {
            delay(1);
        }

        if (frame % 200 == 0) {
            Serial.print("Processing frame: ");
            Serial.println(frame);
        }
    }

    // Convert power to decibels relative to maximum
    float reference_db = 10.0f * log10f(maximum_power);

    for (int i = 0; i < INPUT_SIZE; i++) {

        float power = mel_spectrogram[i];

        if (power < MIN_POWER) {
            power = MIN_POWER;
        }

        float db = 10.0f * log10f(power) - reference_db;

        if (db < -80.0f) db = -80.0f;
        if (db > 0.0f) db = 0.0f;

        mel_spectrogram[i] = db;
    }

    Serial.println("Feature extraction complete");

    Serial.print("Feature extraction latency: ");
    Serial.print((micros() - start) / 1000.0f, 3);
    Serial.println(" ms");
}

// 9. Normalize and quantize model input

void prepareInput() {

    float scale = input->params.scale;
    int zero_point = input->params.zero_point;

    for (int i = 0; i < INPUT_SIZE; i++) {

        // Normalize -80 to 0 dB into 0 to 1
        float normalized =
            (mel_spectrogram[i] + 80.0f) / 80.0f;

        // Convert to INT8 using model quantization parameters
        int q = (int)roundf(
            normalized / scale + zero_point
        );

        if (q < -128) q = -128;
        if (q > 127) q = 127;

        input->data.int8[i] = (int8_t)q;
    }
}

// 10. Execute CNN inference

void classifyAudio() {

    unsigned long start = micros();

    TfLiteStatus status = interpreter->Invoke();

    unsigned long elapsed = micros() - start;

    if (status != kTfLiteOk) {
        Serial.println("Inference failed!");
        return;
    }

    // Dequantize model output
    float score =
        (output->data.int8[0] - output->params.zero_point)
        * output->params.scale;

    int prediction = score >= THRESHOLD ? 1 : 0;

    Serial.println();
    Serial.println("============================");
    Serial.println("SPEAKSENSE LIVE RESULT");
    Serial.println("============================");

    Serial.print("Prediction score: ");
    Serial.println(score, 6);

    Serial.print("Classification threshold: ");
    Serial.println(THRESHOLD, 6);

    Serial.print("Predicted class: ");
    Serial.println(prediction);

    if (prediction == 1) {
        Serial.println("TARGET WORD DETECTED");
    } else {
        Serial.println("NO TARGET WORD DETECTED");
    }

    Serial.print("CNN inference latency: ");
    Serial.print(elapsed / 1000.0f, 3);
    Serial.println(" ms");

    Serial.println("============================");
}

// 11. Initialize SpeakSense

void setup() {

    Serial.begin(115200);
    delay(3000);

    Serial.println();
    Serial.println("SpeakSense Live Detection");

    Serial.print("Total PSRAM: ");
    Serial.println(ESP.getPsramSize());

    Serial.print("Initial free PSRAM: ");
    Serial.println(ESP.getFreePsram());

    allocateMemory();
    initializeHannWindow();

    model = tflite::GetModel(speaksense_model);

    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("Model schema mismatch!");
        stopProgram();
    }

    static tflite::MicroInterpreter static_interpreter(
        model,
        resolver,
        tensor_arena,
        ARENA_SIZE
    );

    interpreter = &static_interpreter;

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("Tensor allocation failed!");
        stopProgram();
    }

    input = interpreter->input(0);
    output = interpreter->output(0);

    if (input->type != kTfLiteInt8 ||
        output->type != kTfLiteInt8 ||
        input->bytes != INPUT_SIZE ||
        output->bytes != 1) {

        Serial.println("Unexpected tensor format!");
        stopProgram();
    }

    Serial.println("CNN initialized successfully");

    Serial.print("Tensor arena used: ");
    Serial.print(interpreter->arena_used_bytes());
    Serial.println(" bytes");

    Serial.print("Remaining free PSRAM: ");
    Serial.println(ESP.getFreePsram());

    Serial.println("SpeakSense is ready!");
}
// Diagnostic: Export microphone samples and CNN input
// for comparison against Google Colab.

void exportDiagnosticData() {

    // Restore quantized input in case inference reused tensor memory.
    prepareInput();

    Serial.println("BEGIN_AUDIO");

    // Export all 128,000 raw microphone samples
    for (int i = 0; i < AUDIO_SAMPLES; i++) {
        Serial.println(audio_buffer[i]);
    }

    Serial.println("END_AUDIO");

    Serial.println("BEGIN_FEATURES");

    // Export all 32,040 quantized CNN input values
    for (int i = 0; i < INPUT_SIZE; i++) {
        Serial.println((int)input->data.int8[i]);
    }

    Serial.println("END_FEATURES");

    Serial.println("Diagnostic export complete");
}
// 12. Main live classification loop

void loop() {

    Serial.println();
    Serial.println("================================");
    Serial.println("SpeakSense - Live Demonstration");
    Serial.println("================================");
    Serial.println("Send S to begin recording.");

    // Wait for the user to start a recording
    while (true) {
        if (Serial.available() > 0) {
            char command = Serial.read();

            if (command == 'S' || command == 's') {
                break;
            }
        }
        delay(10);
    }

    // Allow the speaker to prepare
    Serial.println("Recording begins in 3 seconds...");
    delay(3000);

    // Capture eight seconds of microphone audio
    if (!recordAudio()) {
        Serial.println("Recording failed. Try again.");
        return;
    }

    unsigned long start = micros();

    // Generate Log-Mel spectrogram
    extractFeatures();

    // Normalize and quantize the CNN input
    prepareInput();

    // Execute the embedded CNN
    classifyAudio();

    // Report processing latency
    Serial.print("Total processing latency: ");
    Serial.print((micros() - start) / 1000.0f, 3);
    Serial.println(" ms");

    Serial.println("Demonstration complete.");

    delay(1000);
}