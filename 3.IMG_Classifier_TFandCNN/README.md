# Image Classifier Using TensorFlow and CNN

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange.svg)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg)](https://opencv.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CIFAR--10-lightgrey.svg)](https://www.cs.toronto.edu/~kriz/cifar.html)

A deep-learning image classification project that uses a Convolutional Neural Network (CNN) to classify images into one of ten CIFAR-10 categories.

The project demonstrates the complete image classification workflow:

1. Load the CIFAR-10 dataset.
2. Normalize image pixel values.
3. Train a CNN model.
4. Evaluate model performance.
5. Save the trained model.
6. Load the model and classify a new image.
7. Report the top three prediction classes with confidence scores.

---

## Table of Contents

- [Supported Classes](#supported-classes)
- [Intuition](#intuition)
- [Project Architecture](#project-architecture)
- [CNN Architecture](#cnn-architecture)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Inference Example](#inference-example)
- [Model Information](#model-information)
- [Limitations](#limitations)
- [Retraining](#retraining)
- [Future Improvements](#future-improvements)

---

## Supported Classes

| Index | Class |
|---:|---|
| 0 | Plane |
| 1 | Car |
| 2 | Bird |
| 3 | Cat |
| 4 | Deer |
| 5 | Dog |
| 6 | Frog |
| 7 | Horse |
| 8 | Ship |
| 9 | Truck |

---

## Intuition

An image is represented as a grid of pixels. Each pixel contains red, green, and blue values. A CNN learns visual patterns by progressively analyzing these values:

- **Convolutional layers** identify edges, corners, textures, and object patterns.
- **Pooling layers** reduce spatial dimensions while preserving important features.
- **Flattening** converts 2D feature maps into a 1D feature vector.
- **Dense layers** combine learned features and estimate class relationships.
- **Softmax output** converts the final values into probabilities for ten classes.

For example, the network may learn that curved shapes, wheels, and metal surfaces contribute toward predicting `Car`, while legs and long faces contribute toward `Horse` or `Deer`.

---

## Project Architecture

```mermaid
flowchart LR
    A[Input Image] --> B[OpenCV Read]
    B --> C[BGR to RGB]
    C --> D[Resize to 32 x 32]
    D --> E[Normalize to 0-1]
    E --> F[Load .keras Model]
    F --> G[CNN Feature Extraction]
    G --> H[Dense Classification]
    H --> I[Softmax Probabilities]
    I --> J[Top 3 Classes]
```

### Training and Inference

```mermaid
flowchart TD
    subgraph Training["Training Workflow"]
        T1[CIFAR-10 Dataset] --> T2[Normalize Pixels]
        T2 --> T3[Train CNN]
        T3 --> T4[Evaluate Accuracy]
        T4 --> T5[Save image_classifier.keras]
    end

    subgraph Inference["Inference Workflow"]
        I1[External Image] --> I2[Read with OpenCV]
        I2 --> I3[Convert and Resize]
        I3 --> I4[Normalize]
        I4 --> I5[Load Trained Model]
        I5 --> I6[Predict Top 3 Classes]
    end

    T5 -.-> I5
```

---

## CNN Architecture

```mermaid
flowchart TD
    A["Input<br/>32 x 32 x 3"] --> B["Conv2D<br/>32 filters x 3 x 3<br/>ReLU"]
    B --> C["MaxPooling<br/>2 x 2"]
    C --> D["Conv2D<br/>64 filters x 3 x 3<br/>ReLU"]
    D --> E["MaxPooling<br/>2 x 2"]
    E --> F["Conv2D<br/>64 filters x 3 x 3<br/>ReLU"]
    F --> G["Flatten"]
    G --> H["Dense<br/>64 neurons<br/>ReLU"]
    H --> I["Dense<br/>10 neurons<br/>Softmax"]
```

| Layer | Purpose |
|---|---|
| `Conv2D(32, 3 x 3)` | Extract basic image features |
| `MaxPooling2D(2 x 2)` | Reduce dimensions and retain strong features |
| `Conv2D(64, 3 x 3)` | Learn more complex patterns |
| `MaxPooling2D(2 x 2)` | Downsample feature maps |
| `Conv2D(64, 3 x 3)` | Extract high-level visual features |
| `Flatten()` | Convert feature maps into one vector |
| `Dense(64)` | Learn combinations of extracted features |
| `Dense(10, Softmax)` | Produce a probability for each CIFAR-10 class |

---

## Dataset

This project uses the [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html):

- 60,000 color images
- 32 x 32 pixels
- 10 balanced classes
- 50,000 training images
- 10,000 testing images

The training section currently uses 20,000 training images and 4,000 testing images to reduce training time.

Pixel values are divided by `255`, converting values from the range `0-255` to `0-1`.

---

## Project Structure

```text
3.IMG_Classifier_TFandCNN/
|-- main.py
|-- README.md
|-- OUTPUT.md
|-- image_classifier.keras
|-- car.jpg
|-- deer.jpg
|-- horse.jpg
`-- plane.jpg
```

| File | Description |
|---|---|
| `main.py` | Training and inference source code |
| `image_classifier.keras` | Saved trained Keras model |
| `*.jpg` | Example images used for inference |
| `OUTPUT.md` | Recorded inference result |

---

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd "1.Python_AI_projects/3.IMG_Classifier_TFandCNN"
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**

```bat
.venv\Scripts\activate.bat
```

### 4. Install dependencies

```bash
python -m pip install tensorflow opencv-python numpy matplotlib
```

TensorFlow and Keras versions should remain compatible. Python 3.10-3.12 is a practical choice for TensorFlow on Windows, depending on the installed TensorFlow release.

---

## Usage

The saved model is used by default, so CIFAR-10 does not need to be downloaded or retrained for inference.

Place an image in the project directory and update the image path in `main.py`:

```python
img = cv.imread('car.jpg')
```

Run the classifier:

```bash
python main.py
```

The program prints:

- The original image width and height.
- The number of color channels.
- The top three predicted classes.
- Their confidence percentages.

---

## Inference Example

```text
Original resolution: 735x919, channels: 3
Car: 99.33%
Truck: 0.63%
Cat: 0.03%
```

The model accepts only 32 x 32 RGB input internally. OpenCV first reads the source image, converts it from BGR to RGB, and resizes it to `32 x 32`.

The resized image is not guaranteed to preserve all detail from a large photograph. Resizing can remove important visual information.

---

## Model Information

The recorded model achieved approximately:

- **Test loss:** `1.6703`
- **Test accuracy:** `63.32%`

Training settings used in the project:

| Setting | Value |
|---|---|
| Training images | 20,000 |
| Validation images | 4,000 |
| Epochs | 20 |
| Optimizer | Adam |
| Loss | Sparse categorical crossentropy |
| Output activation | Softmax |
| Saved format | Native Keras `.keras` |

---

## Limitations

- CIFAR-10 images have a low resolution of only 32 x 32 pixels.
- Predictions on real photographs may differ from CIFAR-10 training patterns.
- A large image is resized directly to 32 x 32, which can lose detail.
- Sixty-three percent test accuracy is useful for learning, but not production-grade.
- CIFAR-10 contains only ten broad categories.
- Similar classes such as `Horse` and `Deer` can be confused.

---

## Retraining

To retrain the model:

1. Open `main.py`.
2. Remove or comment out the surrounding triple-quoted training block.
3. Run the training script:

```bash
python main.py
```

4. The newly trained model will be saved as:

```text
image_classifier.keras
```

The original training code uses:

```python
model.fit(
    training_images,
    training_labels,
    epochs=20,
    validation_data=(testing_images, testing_labels)
)
```

---

## Future Improvements

- Train on the complete 50,000-image training set.
- Increase the number of epochs.
- Add data augmentation.
- Add batch normalization and dropout.
- Add a command-line image argument.
- Use a pretrained transfer-learning model such as MobileNet or ResNet.
- Deploy the model using TensorFlow Lite, TensorFlow Serving, or a web interface.
- Add automated tests for preprocessing and model loading.

---

## Author

- **Name:** Adarsh
- **Email:** [iamvoid03@gmail.com](mailto:iamvoid03@gmail.com)
- **GitHub:** [iam-dev-Adarsh](https://github.com/iam-dev-Adarsh)

