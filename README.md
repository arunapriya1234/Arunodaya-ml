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

The following images are screenshots of the current application interface. The camera-module screenshots show the camera-off / waiting state; they are included to demonstrate the interface, not to imply a live recognition result.

### Practice dashboard

<p align="center">
  <img src="docs/images/dashboard.png" alt="Arunodaya practice dashboard" width="85%">
</p>

### Practice modules

**Hasta Mudra recognition**

<p align="center">
  <img src="docs/images/hasta-mudra.png" alt="Hasta Mudra recognition interface" width="85%">
</p>

**Navarasa facial-action cue analysis**

<p align="center">
  <img src="docs/images/navarasa.png" alt="Navarasa analysis interface" width="85%">
</p>

**Body posture and Aramandi practice**

<p align="center">
  <img src="docs/images/body-posture.png" alt="Body posture practice interface" width="85%">
</p>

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

**Recorded training configuration**

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Model | Multi-Layer Perceptron |
| Optimizer | AdamW |
| Loss | Cross Entropy Loss |
| Learning rate | 0.001 |
| Batch size | 32 |
| Epochs | 35 |
| Learning-rate scheduler | Cosine Annealing |
| Regularisation | Dropout |
| Saved model metadata | 47 supported classes |

### Recorded model metrics

The project notes record a final training accuracy of **94.08%** and validation accuracy of **96.42%**.

These are the recorded training and validation metrics. They are not a guarantee of accuracy for every camera, lighting condition, hand position or user. A separately measured real-world test-set result is not stated here.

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
├── docs/images/            # Application screenshots
├── outputs/models/         # Saved model artifacts
├── scripts/                # Data capture and inspection utilities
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
