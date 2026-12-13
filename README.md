Leaf Health Detector

This device analyses leaves (both healthy and diseased) using a model which runs on an ESP32-S3 micro-controller. It also creates a WiFi access point and displays in real-time on a phone both a live video stream and the model prediction. No external internet connection, router or cloud services are needed.

[Note: This is a research prototype. Please see ‘Limitations’ below before trusting model predictions.]


## How it works

```

Leaf -> OV3660 camera -> ESP32-S3 (TFLite Micro, int8 model) -> label

+-- WiFi hotspot "LeafCam" -> phone browser (http://192.168.4.1)

live video + HEALTHY / DISEASED badge

```

Board ESP32-S3-N16R8 (with 16MB flash memory and 8MB OPI PSRAM). Camera: OV3660.

Model input 96×96×3 (int8 data type).

Model ~630KB .tflite file (included in code as model_data.h).

TensorFlow Lite Micro (using Arduino Chirale_TensorFlowLite library).

Approx 650ms per model prediction (on-device). Approx 206KB for model tensor memory.

Classes: 0=diseased; 1=healthy.


Install the Espressif Systems ESP32 package using the Arduino IDE Boards Manager.

Install the Chirale_TensorFlowLite library using the Library Manager.

Open leaf_v4.ino (from firmware/) – and place model_data.h in the same directory.

Set tools options as follows:

Board Esp32s3 Dev Module

Flash Size 16MB (128Mb)

PSRAM OPI PSRAM

Partition Scheme Huge APP (3MB No OTA/1MB SPIFFS)

USB CDC On Boot Enabled

Upload. Then connect to WiFi LeafCam (password 12345678) on your phone. Open http://192.168.4.1 to view the camera feed with model prediction. Prior to distributing the device, edit the AP_SSID and AP_PASS variables to define new names/passwords for the WiFi access point.

Common issues

Problem Solution

Chirale_TensorFlowLite.h: No such file Install the library and re-start Arduino IDE

Invalid FQBN... Esp32s3 Install ESP32 package

Could not allocate tensor arena Change PSRAM type to OPI PSRAM

Incorrect colours Change SWAP_BYTES to false

Camera initialisation fails Confirm that the board uses the same CAMERA_MODEL_ESP32S3_EYE pin configuration as that specified in the sketch.

Retrain using your own images

Place images in leaf_dataset/healthy/ and leaf_dataset/diseased/. Include images captured using the board’s camera.

[Optional] Maintain a separate test set of images (for testing with the camera) in leaf_field_test/ (these are never used for model re-training).

Use Google Colab (selecting GPU option) to run training/leaf_train_eval.py.

Copy the new model_data.h file into the same directory and re-upload.

The script divides images into 70%, 15% and 15%. Output files include plots showing model accuracy and loss together with float, int8 and field test confusion matrices. A metrics.txt file is also produced.

## Results

Complete the following table (using data from metrics.txt):

Evaluation Number of images Accuracy (%)

Held-out test set (int8 model) _n_ _x_

Camera field test (int8 model) _n_ _x_

Add confusion_matrix_int8.png and accuracy_curve.png to docs/images/.

## Limitations

Only 7 images were used to evaluate the initial model – thus the 100% accuracy achieved is not significant.

Many model predictions for leaves had poor confidence levels (between 50-70%). Differences exist between both the training images and the camera on the boards (for example, background, illumination and colour). Retraining using images captured by the boards camera will overcome this issue.

Only healthy and/or diseased outputs are provided – details of specific diseases and plant types are not identified.

The WiFi access point is password secured. Also, whilst in practice only one person can view the video stream from the device at any one time, the web interface does not provide a log-in facility.

## Roadmap

Retrain model using your own image collection (captured using the boards camera).

Produce a confusion matrix and evaluate model accuracy using a test set of images captured using the board’s camera.

[Optional] Store images on the board’s SD card to help create a custom image data set.

## License

Include a LICENSE file. One suitable option is MIT – prior to releasing your project.
