# Arunodaya
### AI-Based Bharatanatyam Learning and Performance Analysis System

<p align="center">
  <strong>Technology Supporting the Art of Bharatanatyam</strong>
</p>

## 1. Project Overview

Arunodaya is an AI-assisted Bharatanatyam learning and practice system designed to help students practise important aspects of classical dance.

The application combines computer vision, gesture recognition and audio signal processing to provide feedback on Hasta Mudras, facial expressions, body posture, Aramandi and musical pitch.

It provides a practice interface where students can use a webcam, microphone or uploaded video to explore and improve selected aspects of their performance.

## 2. Why I Chose This Project

I have always felt that Bharatanatyam is more than just a dance form. It is a beautiful combination of expressions, movements, rhythm and storytelling that carries a lot of our Indian culture and tradition.

I wanted to work on something different from the usual technical projects. That's when I thought about combining technology with Bharatanatyam.

Learning classical dance requires a lot of practice, patience and attention to detail. Things like hand gestures, facial expressions and body posture take time to understand and perfect. I wanted to explore whether technology could help students practise these aspects and get some basic feedback even when an instructor isn't around.

That's how I came up with Arunodaya.

Through this project, I wanted to bring together my interest in technology and the idea of supporting our traditional art forms. It has also been a great opportunity for me to learn how computer vision, gesture recognition and audio processing can be used in a real-world application.

My aim is simple: to make Bharatanatyam practice more accessible while keeping the beauty and importance of traditional learning alive.

## 3. Problem Statement

Learning Bharatanatyam requires consistent practice and guidance. Students need to understand and improve hand gestures, facial expressions, body posture, basic dance positions and rhythm.

However, students may not always have access to an instructor during their individual practice sessions. Identifying mistakes and understanding where improvement is needed can therefore be challenging.

Arunodaya explores how technology can support independent practice by providing basic visual and audio feedback.

## 4. Proposed Solution

Arunodaya provides a practice platform that uses a camera and microphone to analyse selected elements of Bharatanatyam.

The system includes:

- Hand gesture recognition for supported Hasta Mudras.
- Facial expression analysis using facial blendshape information.
- Body posture feedback using body landmarks.
- Geometric assessment for selected Aramandi measurements.
- Basic musical pitch estimation through microphone input.
- Video-based analysis and practice history.

The application is designed as a learning aid and does not replace the guidance of a trained Bharatanatyam instructor.

## 5. Project Objectives

1. Recognise supported Bharatanatyam hand gestures.
2. Provide basic facial expression-related feedback.
3. Analyse selected body posture measurements.
4. Support Aramandi practice through geometric assessment.
5. Provide basic pitch guidance using microphone input.
6. Allow students to practise through a web-based interface.
7. Support uploaded-video analysis and practice history.
8. Make Bharatanatyam practice more accessible through technology.

## 6. Key Features

| Feature | Description |
|---|---|
| Hasta Mudra Recognition | Identifies supported hand gestures using a trained PyTorch model. |
| Navarasa Analysis | Estimates expression-related feedback using facial blendshapes and heuristic rules. |
| Body Posture Analysis | Examines body landmark positions and alignment. |
| Aramandi Assessment | Evaluates selected posture measurements using geometric rules. |
| Pitch Guidance | Estimates musical pitch from microphone audio. |
| Live Practice | Supports camera-based practice. |
| Video Analysis | Allows users to upload videos for analysis. |
| Practice Dashboard | Provides access to practice activities and results. |
| Learning Resources | Provides Bharatanatyam learning material. |
| Practice History | Allows users to review recorded practice activity. |

## 7. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main application and processing language |
| OpenCV | Image and video processing |
| MediaPipe | Hand, face and body landmark detection |
| PyTorch | Hasta Mudra classification model |
| NumPy | Numerical operations |
| Flask | Web application backend |
| HTML, CSS and JavaScript | Web interface |
| Pytest | Automated testing |
| Audio Signal Processing | Musical pitch estimation |

## 8. System Architecture

Arunodaya follows a modular architecture in which the user interface communicates with Python-based processing modules.

### 8.1 High-Level Architecture

```mermaid
flowchart TD
    A[User] --> B[Arunodaya Interface]
    B --> C[Camera Input]
    B --> D[Microphone Input]
    B --> E[Video Upload]

    C --> F[MediaPipe Processing]
    D --> G[Audio Signal Processing]
    E --> H[Video Processing]

    F --> I[Hasta Mudra Model]
    F --> J[Face and Pose Analysis]
    G --> K[Pitch Estimation]
    H --> L[Frame Analysis]

    I --> M[Feedback and Results]
    J --> M
    K --> M
    L --> M

       M --> N[Practice Dashboard]
```

### 8.2 Hasta Mudra Recognition Workflow

```mermaid
flowchart TD
    A[Camera Frame] --> B[Hand Detection]
    B --> C[Extract 21 Hand Landmarks]
    C --> D[Extract 3D Coordinates]
    D --> E[Normalize Landmark Coordinates]
    E --> F[Create 126-Dimensional Feature Vector]
    F --> G[PyTorch MLP Classifier]
    G --> H[Predicted Mudra]
    H --> I[Display Result]
```

## 9. Detailed Module Description

### 9.1 Hasta Mudra Recognition

Hasta Mudra recognition is one of the main modules of Arunodaya.

The system uses MediaPipe HandLandmarker to identify hand landmarks from camera frames.

Each hand contains 21 landmarks. Each landmark provides three coordinate values:

- X coordinate
- Y coordinate
- Z coordinate

For two hands, the extracted information can form a 126-dimensional feature vector.

The landmarks are normalised before being passed to a PyTorch-based Multi-Layer Perceptron (MLP) classifier.

The classifier predicts one of the supported Hasta Mudra classes.

### 9.2 Navarasa and Facial Expression Analysis

This module explores facial expression-related feedback using MediaPipe facial blendshape information.

The system examines selected facial features and applies custom heuristic rules to estimate expression-related feedback.

It is intended as a basic practice aid rather than a complete interpretation of the nine traditional Rasas.

### 9.3 Body Posture Analysis

The body posture module uses MediaPipe Pose to identify important body landmarks.

The extracted landmarks are used to examine selected body positions and alignment.

This module provides basic feedback that can help students become more aware of their posture while practising.

### 9.4 Aramandi Assessment

Aramandi is an important posture in Bharatanatyam.

Arunodaya uses selected body landmarks and geometric rules to assess aspects of the posture.

The assessment is based on measurable landmark positions and should be treated as basic technical feedback, not a replacement for expert instruction.

### 9.5 Carnatic Music Pitch Guidance

The pitch guidance module uses microphone input to estimate the pitch of an audio signal.

It applies autocorrelation-based signal processing to estimate the fundamental frequency.

The estimated frequency is used to provide basic pitch-related guidance during practice.

## 10. Dataset and Model Development

### 10.1 Dataset

The Hasta Mudra recognition module uses a labelled hand gesture image dataset.

The dataset is processed to extract hand landmark information for model development.

The extracted landmarks are converted into numerical feature vectors that can be used for training and evaluation.

### 10.2 Feature Extraction

MediaPipe HandLandmarker identifies 21 landmarks for each hand.

Each landmark contains three coordinate values.

For a two-hand input:

\[
21 \times 3 \times 2 = 126
\]

This produces a 126-dimensional input feature vector.

### 10.3 Model Architecture

The Hasta Mudra classifier uses a PyTorch-based Multi-Layer Perceptron.

The model contains:

- Input layer for landmark features.
- Fully connected hidden layers.
- Batch Normalisation.
- ReLU activation.
- Dropout for regularisation.
- Output layer for supported gesture classes.

### 10.4 Training Configuration

The training configuration includes:

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Model | Multi-Layer Perceptron |
| Optimizer | AdamW |
| Loss Function | Cross Entropy Loss |
| Learning Rate | 0.001 |
| Batch Size | 32 |
| Training Epochs | 35 |
| Learning Rate Scheduler | Cosine Annealing |
| Dropout | Used in hidden layers |

### 10.5 Model Evaluation

The model is evaluated using validation data to monitor its performance during training.

The best-performing validation checkpoint is selected for model evaluation and prediction.

The reported validation accuracy should be understood as a validation result, not as a guarantee of performance on every real-world camera input.


## 11. Results and Performance

The Hasta Mudra recognition model was evaluated using validation data during training.

The recorded model metrics are:

| Metric | Result |
|---|---:|
| Validation Accuracy | 96.42% |
| Final Training Accuracy | 94.08% |
| Supported Mudra Classes in Saved Model Metadata | 47 |

These results represent the recorded training and validation performance of the saved model. They should not be interpreted as guaranteed accuracy for every real-world practice session.

### 11.1 Testing

The project includes automated tests to check important application components.

The recorded test results are:

- 40 automated tests passed.
- Python compilation checks completed successfully.
- Package dependency checks completed successfully.

These tests help verify software functionality. They do not independently establish model accuracy across different users, lighting conditions or camera environments.

## 12. Application Screenshots

Screenshots can be added here to demonstrate the application interface and its features.

Suggested screenshots:

| Screenshot | Suggested File |
|---|---|
| Main Dashboard | `screenshots/dashboard.png` |
| Hasta Mudra Recognition | `screenshots/mudra-recognition.png` |
| Navarasa Analysis | `screenshots/navarasa.png` |
| Body Posture Analysis | `screenshots/posture-analysis.png` |
| Aramandi Assessment | `screenshots/aramandi.png` |
| Pitch Guidance | `screenshots/pitch-guidance.png` |

Add the actual screenshots to the repository before using these paths.

## 13. Project Structure

The following is a high-level overview of the project structure. The exact files and folders may vary based on the current implementation.

```text
Arunodaya-ml/
│
├── data/
│
├── outputs/
│   └── models/
│
├── services/
│
├── templates/
│
├── static/
│
├── tests/
│
├── main.py
├── web_app.py
├── train.py
├── test_camera.py
├── requirements.txt
└── README.md
```

## 14. Installation and Setup

Follow these steps to set up Arunodaya on your local system.

### 14.1 Prerequisites

Make sure the following are installed:

- Python 3.13
- Git
- Visual Studio Code (recommended)
- A webcam
- A microphone

### 14.2 Clone the Repository

```bash
git clone https://github.com/arunapriya1234/Arunodaya-ml.git
cd Arunodaya-ml

```

### 14.3 Create a Virtual Environment

Create a Python virtual environment:

```bash
py -3.13 -m venv venv
```

Activate the environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 14.4 Install Dependencies

Install the required packages:

```bash
pip install -r requirements.txt
```

## 15. Running the Application

### 15.1 Run the Web Application

Start the Flask web application:

```bash
python web_app.py
```

Open the local URL displayed in the terminal in your web browser.

### 15.2 Run the Desktop Application

To start the desktop-based practice application:

```bash
python main.py
```

### 15.3 Run Camera Testing

To check camera-related functionality:

```bash
python test_camera.py
```

## 16. Testing

Arunodaya includes automated tests to check important application components.

Run the tests using:

```bash
pytest
```

For detailed test output:

```bash
pytest -v
```

The recorded project test results include 40 passed automated tests.

## 17. Limitations

Arunodaya is an academic project and has certain limitations:

- Gesture recognition is limited to the classes supported by the trained model.
- Recognition performance can vary depending on lighting, camera quality and hand positioning.
- Facial expression feedback is based on blendshape information and heuristic rules.
- Body posture and Aramandi feedback depend on detected body landmarks and geometric measurements.
- Pitch estimation may be affected by background noise and audio quality.
- The feedback system does not replace guidance from an experienced Bharatanatyam teacher.

## 18. Future Enhancements

Possible future improvements include:

1. Expanding the Hasta Mudra dataset and supported gesture classes.
2. Improving recognition across different lighting and camera conditions.
3. Developing more detailed facial expression analysis.
4. Improving body posture and Aramandi assessment.
5. Adding structured Bharatanatyam lessons and guided practice sessions.
6. Improving pitch guidance and audio feedback.
7. Supporting more languages.
8. Developing a mobile-friendly application.
9. Adding progress tracking and personalised practice recommendations.

## 19. Applications and Impact

Arunodaya explores how technology can support the learning and practice of traditional Indian classical dance.

Potential applications include:

- Supporting independent Bharatanatyam practice.
- Helping students understand selected hand gestures.
- Providing basic feedback on facial expressions and posture.
- Supporting practice outside regular dance classes.
- Encouraging the use of technology in traditional art education.

The project aims to make selected aspects of Bharatanatyam practice more accessible while respecting the importance of traditional teaching.

## 20. Conclusion

Arunodaya brings together technology and Bharatanatyam through computer vision, gesture recognition and audio signal processing.

The project explores how hand gestures, facial expressions, body posture, Aramandi and musical pitch can be analysed to provide basic practice feedback.

Developing this application has provided an opportunity to apply technical concepts to a real-world learning challenge while exploring ways to support traditional Indian art forms.

Arunodaya is a step towards making technology a useful companion in the learning and practice of Bharatanatyam.

---

## 21. Project Information

**Project Title:** AI-Based Bharatanatyam Learning and Performance Analysis System

**Project Name:** Arunodaya

**Developed by:** Aruna Priya D

**Institution:** Dayananda Sagar University

**Department:** Computer Science and Engineering

**Academic Year:** 2026-2027

---

<p align="center">
  <strong>Arunodaya</strong><br>
  Technology Supporting the Art of Bharatanatyam
</p>