# SpeakSense

Embedded speech classification using a quantized convolutional neural network (CNN) on the Seeed Studio XIAO ESP32-S3 Sense.

**Author:** Tiranke Kaba  
**Institution:** New York Institute of Technology (NYIT)  
**Course:** EENG 860: Efficient AI \& ML

## Overview

SpeakSense is a proof of concept for a future wearable device that detects selected profanity in spoken English. The prototype records 8ds audio clips, extracts log-Mel spectrogram features, and performs binary classification directly on a microcontroller. A Windows dashboard displays the result through a USB serial connection.

The system detects the presence of selected target words, not individual word counts, hate speech, speaker identity or intent. It does not continuously monitor audio.

## Project highlights

* 6,433 trainable parameters; final INT8 model: 13,544 bytes.
* V1 quantization reduced model storage by approximately 55.1% (30,392 to 13,648 bytes).
* V3 reduced offline false positives from 96 to 19 compared with V1, at their respective selected thresholds.
* Audio processing and inference run locally on the microcontroller.

## Project files

* [Final Google Colab notebook](notebooks/SpeakSense_Final_Submission.ipynb) — data preparation, training, evaluation and model export.
* [Final project presentation](docs/EENG780_SpeakSense_Final_Project_Kaba.pptx) — 15 slides with speaker notes.
* [Arduino firmware and model headers](firmware/SpeakSense/) — embedded implementation.
* [Windows dashboard](dashboard/SpeakSense_Dashboard.ps1) — serial-connected visual feedback.

## System architecture

```mermaid
flowchart LR
 A\\\\\\\[Digital microphone] --> B\\\\\\\[8-second audio clip]
 B --> C\\\\\\\[Log-Mel features]
 C --> D\\\\\\\[INT8 CNN on ESP32-S3]
 D --> E\\\\\\\[USB serial]
 E --> F\\\\\\\[PowerShell dashboard]
```

## Hardware and development environment

|Component|Specifications|
|-|-|
|XIAO ESP32-S3 Sense|Dual-core 32-bit Xtensa LX7, up to 240 MHz, 8 MB PSRAM, 8 MB flash|
|Integrated microphone|Pulse Density Modulation (PDM), clock GPIO 42, data GPIO 41|
|ASUS laptop|Intel Core i3-1115G4, 3.00 GHz base clock, 8 GB RAM, Windows 11 Home 22H2|
|Apple USB-C cable|2 m; power, programming and serial communication|
|Software|Google Colab, TensorFlow, Arduino IDE, Windows PowerShell|

No external display or battery was used. Classification runs on the board, not the laptop.

## Dataset and preprocessing

The [English Spontaneous Profanity dataset](https://huggingface.co/datasets/Lameus/en_spontaneous_profanity) contains Common Voice and spontaneous recordings. The original 2,332 recordings were reduced to 2,331 after removing one unusable recording: 422 positive and 1,909 negative examples. Labels were generated from transcripts. Repeated transcripts were grouped when partitioning the dataset; speaker independence was not established.

|Parameter|Value|
|-|-|
|Sample rate|16 kHz, mono|
|Clip length|8 seconds (128,000 samples)|
|FFT size|512|
|Window / hop|400 / 160 samples (25 / 10 ms)|
|Mel bands|40|
|Feature shape|40 × 801 × 1|
|Normalization|-80 to 0 dB mapped to 0–1|

## Model development

The CNN uses three convolutional blocks (8, 16 and 32 filters), pooling, a 16-unit dense layer, dropout and a sigmoid output. The model has 6,433 trainable parameters.

* **V1:** Global average pooling baseline.
* **V2:** Global max pooling and revised training/validation partition.
* **V3:** Gaussian feature noise and 100 synthetic negative feature arrays; fresh training weights. These arrays are not verified microphone silence.

## Historical test results

|Model|Accuracy|Precision|Recall|F1|False positives|
|-|-:|-:|-:|-:|-:|
|V1 float|63.5%|9.4%|38.5%|15.2%|96|
|V2 float|77.2%|22.5%|69.2%|34.0%|62|
|V3 float|88.9%|36.7%|42.3%|39.3%|19|
|V3 INT8|88.6%|35.5%|42.3%|38.6%|20|

The test set contains 281 negative and 26 positive recordings. An all-negative classifier achieves 91.5% accuracy; precision, recall and F1 are therefore essential. Threshold selection objectives differ between versions, and the test set was consulted across iterations. These results are exploratory, not independent final validation.

## Embedded deployment

The final V3 model was converted to full 8-bit integer (INT8) TensorFlow Lite format, with a reported model size of **13,544 bytes**. Audio acquisition, feature extraction and inference execute on the ESP32-S3. Live thresholds were adjusted separately from offline evaluation. Live detection remained intermittent, particularly for some words within sentences.

## Embedded performance and live demonstration

|Measurement|Reported value|
|-|-:|
|Tensor arena used|290,660 bytes|
|Audio recording|8 seconds|
|Feature extraction|2.15 seconds|
|CNN inference|0.78 seconds|
|Recording start to result|10.97 seconds|

The total excludes the three-second countdown. The final presentation reports four correct classifications out of five recordings at a live threshold of 0.20, followed by experimentation at 0.10. These limited observations are not a generalizable accuracy estimate. The packaged sketch has been updated to use the documented 0.10 live demonstration threshold. This change has not been rebuilt or tested on hardware.

## Reproduce the training workflow

1. Open [the final submission notebook](notebooks/SpeakSense_Final_Submission.ipynb) in Google Colab.
2. Run sections in order, using a separate Google Drive folder for reproduced artifacts.
3. Download the dataset through the notebook, subject to its licensing terms. The dataset contains explicit language.
4. Train and evaluate the three versions, then export the V3 INT8 model and embedded headers.



Note: Historical metrics may differ on reruns. The final submission notebook has not been independently rerun end to end after packaging. The supplied firmware, model and Mel filter headers are included. The packaged firmware uses a live threshold of 0.10, distinct from the offline V3 evaluation threshold of approximately 0.6643.

## Run the embedded prototype

1. Open `firmware/SpeakSense/SpeakSense.ino` in Arduino IDE. Install the Espressif ESP32 board package and Chirale\_TensorFlowLite library. Select XIAO\_ESP32S3 and enable PSRAM.
2. Connect the board by USB, select its serial port and upload the sketch.
3. Close Arduino Serial Monitor. Edit the dashboard script port name if your board is not on COM3.
4. In Windows PowerShell, run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\\\\\\\\dashboard\\\\\\\\SpeakSense\\\\\\\_Dashboard.ps1` from the repository root. Click Start Recording. The displayed threshold updates when the board reports it.

## Limitations and future work

* Class imbalance and limited examples of some target words.
* No speaker identification or separation of nearby speech and media playback.
* Fixed duration recordings rather than continuous streaming.
* Further independent testing, threshold calibration and wearable power design are needed.

## References

* [Hugging Face dataset](https://huggingface.co/datasets/Lameus/en_spontaneous_profanity)
* [Seeed Studio hardware documentation](https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/)
* [TensorFlow Lite for Microcontrollers](https://www.tensorflow.org/lite/microcontrollers)
* OpenAI ChatGPT — development assistance, debugging and documentation.

## Project status

Academic prototype. No software license has been selected yet. Dataset and third-party dependencies remain subject to their respective terms.

