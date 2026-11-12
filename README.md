<div align="center">

# ARUNODAYA

### AI-Based Bharatanatyam Learning and Performance Analysis System

**Technology supporting the art of Bharatanatyam**

A web-based practice environment exploring how computer vision and audio signal processing can support students as they learn selected elements of classical dance.

[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask-black?logo=flask)](https://flask.palletsprojects.com/)
[![PyTorch](https://img.shields.io/badge/Model-PyTorch-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MediaPipe](https://img.shields.io/badge/Vision-MediaPipe-4285F4)](https://ai.google.dev/edge/mediapipe/solutions/guide)

</div>

---

## At a glance

Arunodaya is an AI-assisted Bharatanatyam learning and practice system. It brings selected practice activities into one login-protected web application, with independent modules for hand gestures, facial-action cues and body posture.

| Project detail | Information |
|---|---|
| Project | Arunodaya |
| Full title | AI-Based Bharatanatyam Learning and Performance Analysis System |
| Application | Flask web application |
| Main focus | Hasta Mudra, Navarasa-related facial cues and body posture |
| Gesture model | PyTorch Multi-Layer Perceptron (MLP) |
| Landmark processing | MediaPipe |
| Institution | Dayananda Sagar University |
| Department | Computer Science and Engineering |
| Academic year | 2026–2027 |

## The idea

Bharatanatyam combines hand gestures, expressions, posture, movement and rhythm. Students develop these elements through repeated practice and guidance. However, instructor support may not always be available during individual practice.

Arunodaya explores how camera- and microphone-based tools can provide **basic, technology-assisted practice feedback**. It is designed as a companion to traditional instruction—not a replacement for a qualified Bharatanatyam teacher.

## Application preview

The following screenshots show the current application interface. The three camera-module screenshots show the camera-off waiting state; they do not represent live recognition results.

### Practice dashboard

<p align="center">
  <img src="docs/images/dashboard.png" alt="Arunodaya practice dashboard with separate Hasta Mudra, Navarasa and body posture cards" width="85%">
</p>

*The dashboard provides separate entry points for the three practice modules.*

### Practice modules

**Hasta Mudra recognition**

<p align="center">
  <img src="docs/images/hasta-mudra.png" alt="Hasta Mudra practice page showing the camera-off state and prediction panel" width="85%">
</p>

*The Hasta page shows the camera preview area, practice target selector and prediction panel.*

**Navarasa facial-action cue analysis**

<p align="center">
  <img src="docs/images/navarasa.png" alt="Navarasa practice page showing the camera-off state and approximate expression cue panel" width="85%">
</p>

*The Navarasa page presents approximate facial-action cues and indicates when it is waiting for camera input.*

**Body posture and Aramandi practice**

<p align="center">
  <img src="docs/images/body-posture.png" alt="Body posture practice page showing the camera-off state and alignment feedback panel" width="85%">
</p>

*The posture page shows the pose preview area and alignment feedback panel.*

## Key features

| Module | What it does |
|---|---|
| Hasta Mudra Recognition | Detects hand landmarks and classifies supported gestures using a trained PyTorch model. |
| Navarasa Analysis | Displays approximate facial-action cue estimates from MediaPipe blendshape information. |
| Body Posture Analysis | Uses body landmarks to examine selected posture and alignment cues. |
| Aramandi Assessment | Applies geometric rules to selected body-landmark measurements. |
| Practice Dashboard | Provides a central page with links to the independent practice modules. |
| Student account area | Provides login, registration and profile access. |
| Hasta learning | Presents a structured list of traditional Hasta gestures, including practice availability where supported. |
| Pitch guidance | Uses microphone input and autocorrelation-based signal processing to estimate fundamental frequency. |

## How it works

### High-level system architecture

```mermaid
flowchart TD
    A[Student] --> B[Arunodaya Web Interface]
    B --> C[Flask Application]
    C --> D[Practice Modules]

    D --> E[Hasta Mudra]
    D --> F[Navarasa Cues]
    D --> G[Body Posture and Aramandi]
    D --> H[Pitch Guidance]

    E --> I[Camera Frames]
    I --> J[MediaPipe Hand Landmarks]
    J --> K[Landmark Normalisation]
    K --> L[PyTorch MLP Classifier]
    L --> M[Gesture Prediction]

    F --> N[Face Blendshape Cues]
    G --> O[MediaPipe Pose Landmarks]
    H --> P[Microphone Audio]
    P --> Q[Autocorrelation Pitch Estimate]

    M --> R[Practice Feedback]
    N --> R
    O --> R
    Q --> R
```

### Hasta Mudra recognition pipeline

```mermaid
flowchart LR
    A[Camera frame] --> B[Hand detection]
    B --> C[21 landmarks per hand]
    C --> D[3D landmark coordinates]
    D --> E[Normalisation]
    E --> F[Feature vector]
    F --> G[PyTorch MLP]
    G --> H[Predicted Hasta class]
```

For a two-hand input, the landmark representation contains:

\[
21 \text{ landmarks} \times 3 \text{ coordinates} \times 2 \text{ hands}
= 126 \text{ features}
\]

The application uses the available hand landmarks as numerical input to the classifier. Predictions are limited to the classes supported by the saved model.

## Model development

### Hasta Mudra classifier

The gesture classifier is based on a PyTorch Multi-Layer Perceptron (MLP). MediaPipe HandLandmarker is used to obtain hand landmarks from camera frames. The landmark coordinates are normalised before classification.

**Training pipeline configuration**

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Model | Multi-Layer Perceptron |
| Optimizer | AdamW |
| Loss | Cross Entropy Loss |
| Learning rate | 0.001 |
| Batch size | 32 |
| Epoch default | 40 in `train.py` CLI; 35 in the trainer function |
| Learning-rate scheduler | Cosine Annealing |
| Regularisation | Dropout |
| Saved model metadata | 47 supported classes |

## Machine Learning Results & Visualisation

The figures below are generated by `python scripts/generate_ml_visualizations.py`. Training curves use saved per-epoch histories; evaluation plots are recomputed from saved checkpoints and their corresponding splits. All PNGs are saved at 300 DPI. The browser Navarasa module uses heuristic blendshape cues; the Navarasa CNN results below are from separate image-classification experiments.

| Model | Evaluation split | Samples | Accuracy |
|---|---|---:|---:|
| Hasta Mudra MLP | Cached validation features | 6,766 | 96.31% |
| Navarasa CNN | Test split | 2,210 | 73.94% |
| Navarasa CNN, grouped split v1 | Validation split | 1,657 | 70.49% |

Validation results are not test results. The grouped Navarasa run did not load an independent test split.

### Hasta Mudra MLP — validation results

The saved 47-class MLP was evaluated using `outputs/models/landmark_mlp/model.pt` and the validation arrays in `outputs/mudra_landmarks_cache.npz`. The cache contains 6,766 labelled feature vectors; 46 classes have validation examples. **Swastikam has zero validation support**, so no class-wise result can be measured for that class. These figures describe validation data only; no independent Hasta test split was found.

The saved metadata records 94.08% final training accuracy and 96.42% best validation accuracy. A fresh evaluation of the current saved weights against the current cached validation features gives 96.31%. The re-evaluated value is used in the figures above; the metadata value is retained here as a historical record, not treated as a test result.

<p align="center">
  <img src="docs/graphs/hasta-validation-confusion-matrix.png" alt="47-class Hasta MLP confusion matrix on 6,766 cached validation feature vectors; Swastikam has no validation examples" width="100%">
</p>

*Validation confusion matrix: rows are actual mudras and columns are predicted mudras. The blank Swastikam row reflects the absence of validation examples.*

<p align="center">
  <img src="docs/graphs/hasta-validation-classification-report.png" alt="Hasta MLP validation classification report with precision, recall, F1-score and support for all 47 classes" width="85%">
</p>

*Validation precision, recall, F1-score and support for every model class. Metrics for Swastikam are undefined because its support is zero.*

<p align="center">
  <img src="docs/graphs/hasta-validation-classwise-accuracy.png" alt="Class-wise Hasta MLP validation accuracy for all 47 classes, with support counts and overall accuracy" width="85%">
</p>

*Class-wise accuracy is shown as recall, with each class's validation support. Swastikam is marked as having no validation samples rather than assigned a fabricated score.*

<p align="center">
  <img src="docs/graphs/hasta-validation-sample-predictions.png" alt="Seeded sample of Hasta MLP validation predictions showing actual label, predicted label and maximum softmax confidence" width="85%">
</p>

*A seeded sample of validation predictions. Confidence is the maximum softmax output; it is not calibrated. The feature cache contains landmarks and labels but no original image paths, so this is a prediction table rather than a photo montage.*

### Navarasa CNN — original split

The curves use the saved per-epoch history. The test confusion matrix was regenerated by evaluating the saved best checkpoint on the existing test CSV; the computed 73.94% matches the saved test metric. The split is random and image-level, so performer-independent separation is not established.

<p align="center">
  <img src="docs/graphs/navarasa-cnn/accuracy_curve.png" alt="Navarasa CNN training and validation accuracy by epoch from saved training history" width="85%">
</p>

*Training and validation accuracy across the recorded epochs.*

<p align="center">
  <img src="docs/graphs/navarasa-cnn/loss_curve.png" alt="Navarasa CNN training and validation loss by epoch from saved training history" width="85%">
</p>

*Training and validation loss across the recorded epochs.*

<p align="center">
  <img src="docs/graphs/navarasa-cnn/test_confusion_matrix.png" alt="Navarasa CNN confusion matrix evaluated on 2,210 test images" width="85%">
</p>

*Test-set confusion matrix from the saved Navarasa CNN checkpoint.*

### Navarasa CNN — grouped split v1 (2026-11-10)

The grouped-split plots come from its saved epoch history and best checkpoint. Its confusion matrix and 70.49% accuracy are validation results only; the saved evaluation states that the independent test split was not loaded.

<p align="center">
  <img src="docs/graphs/navarasa-grouped-v1/accuracy_curve.png" alt="Navarasa grouped split v1 training and validation accuracy by epoch" width="85%">
</p>

*Training and validation accuracy for the grouped split v1 run.*

<p align="center">
  <img src="docs/graphs/navarasa-grouped-v1/loss_curve.png" alt="Navarasa grouped split v1 training and validation loss by epoch" width="85%">
</p>

*Training and validation loss for the grouped split v1 run.*

<p align="center">
  <img src="docs/graphs/navarasa-grouped-v1/validation_confusion_matrix.png" alt="Navarasa grouped split v1 confusion matrix evaluated on 1,657 validation images" width="85%">
</p>

*Validation confusion matrix; this is not an independent test result.*

### Missing Hasta artifacts

The Hasta training code does not save per-epoch loss or accuracy history, so Hasta training and validation curves cannot be reconstructed from final accuracy values. The CLI defaults to 40 epochs and the trainer function defaults to 35; the actual run length is not recorded. To generate curves, save a same-run history file such as `outputs/models/landmark_mlp/training_history.json` with `epoch`, `train_loss`, `train_accuracy`, `validation_loss` and `validation_accuracy` for every epoch.

An independent Hasta test evaluation also requires a labelled test split not used for training or validation—for example, a feature cache with `X_test`, `y_test` and the matching `classes`, or raw test images organized by mudra so their landmarks can be extracted. The current Hasta cache contains only training and validation arrays.

## Automated testing

The recorded software test results are:

- **49** Python tests passed.
- **5** Node.js browser-camera tests passed.
- Python compilation checks completed successfully.
- Package dependency checks completed successfully.

Automated software tests help check application behaviour. They do not, by themselves, establish model accuracy or generalisation across users and environments.

## Technology stack

| Technology | Role |
|---|---|
| Python | Main application and processing language |
| Flask | Web application backend |
| OpenCV | Image and video processing |
| MediaPipe | Hand, face and body landmark detection |
| PyTorch | Hasta Mudra classification |
| NumPy | Numerical operations |
| HTML, CSS and JavaScript | Web interface and browser interactions |
| Pytest | Python automated testing |
| Audio signal processing | Fundamental-frequency estimation |

## Run locally

### 1. Prerequisites

- Python 3.13
- Git
- Webcam
- Microphone (for pitch-related functionality)
- Windows, macOS or Linux

### 2. Clone the repository

```bash
git clone https://github.com/arunapriya1234/Arunodaya-ml.git
cd Arunodaya-ml
```

### 3. Create a virtual environment

```bash
py -3.13 -m venv venv
```

### 4. Activate it

**Windows PowerShell**

```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Start the web application

```bash
python web_app.py
```

Open the local address printed in the terminal. In the current local setup, this is:

```text
http://127.0.0.1:5000
```

Register or sign in to open the practice dashboard. Allow camera or microphone access only when using a module that needs it.

### Optional: run the desktop application

```bash
python main.py
```

### Optional: test camera access

```bash
python test_camera.py
```

### Run automated tests

```bash
pytest
```

For verbose output:

```bash
pytest -v
```

## Project structure

The following is a **high-level guide**; check the repository for the exact current file and folder names.

```text
Arunodaya-ml/
├── adapters/               # Hand, pose and face detection adapters
├── core/                   # Landmark and model logic
├── dataset/                # Training and validation data
├── datasets/               # Additional dataset resources
├── docs/
│   ├── graphs/             # Model training and evaluation plots
│   └── images/             # Application screenshots
├── outputs/models/         # Saved model artifacts
├── scripts/                # Data capture, inspection and visualisation utilities
├── services/               # Application processing services
├── static/                 # CSS, JavaScript and static assets
├── templates/              # Flask HTML templates
├── tests/                  # Automated tests
├── main.py                 # Desktop application entry point
├── web_app.py              # Flask web application entry point
├── train.py                # Model training entry point
├── requirements.txt        # Python dependencies
└── README.md
```

## Responsible use and limitations

- Gesture recognition is limited to the classes supported by the trained model.
- Recognition may vary with lighting, camera quality, distance and hand positioning.
- Navarasa output is based on heuristic facial-action cues. It does **not** identify a person's actual emotions or provide a validated interpretation of the nine Rasas.
- Body posture and Aramandi feedback depend on detected landmarks and selected geometric measurements.
- Pitch estimation can be affected by background noise and audio quality.
- The system provides basic technical practice cues and does not replace feedback from an experienced Bharatanatyam teacher.

## Future work

Potential improvements include:

1. Expanding and diversifying the Hasta Mudra dataset.
2. Evaluating gesture recognition on a separate, independently collected test set.
3. Improving robustness under different lighting and camera conditions.
4. Refining posture and Aramandi feedback with expert-reviewed criteria.
5. Expanding structured learning resources and guided practice.
6. Improving pitch guidance in noisy environments.
7. Adding more language options and mobile-friendly layouts.
8. Building clearer practice-progress visualisations.

## Project information

| | |
|---|---|
| Project name | Arunodaya |
| Project title | AI-Based Bharatanatyam Learning and Performance Analysis System |
| Developer | Aruna Priya D |
| Institution | Dayananda Sagar University |
| Department | Computer Science and Engineering |
| Academic year | 2026–2027 |

---

<div align="center">

**ARUNODAYA — Technology supporting the art of Bharatanatyam**

*Rooted in tradition. Growing with technology.*

</div>
