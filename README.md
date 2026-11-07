## System Architecture

```mermaid
flowchart TD
    A[Camera / Video Input] --> B[MediaPipe]
    B --> C[Hand Landmarks]
    B --> D[Face Blendshapes]
    B --> E[Body Pose Landmarks]

    C --> F[Landmark Normalization]
    F --> G[PyTorch MLP]
    G --> H[Hasta Mudra Recognition]

    D --> I[Navarasa Rule-Based Analysis]
    E --> J[Posture and Aramandi Analysis]

    K[Microphone Input] --> L[Pitch Estimation]

    H --> M[Practice Feedback]
    I --> M
    J --> M
    L --> M

    M --> N[Flask Web Application]
    N --> O[Practice Dashboard]
```