<p align="center">
  <img src="docs/banner.png" width="100%" alt="LungVision AI banner" />
</p>

# LungVision AI 🫁

### Understand chest X-rays, one explanation at a time.

**LungVision AI is an AI-powered, explainable chest X-ray classification application. It detects thoracic diseases from frontal chest X-rays using EfficientNet-B0 and shows why the model made each prediction with Grad-CAM heatmaps and a clinical-style report.**

<p align="center">
  <a href="https://lungvision-ai-clarity.lovable.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Try%20LungVision-6D28D9?style=for-the-badge" alt="Try LungVision AI" />
  </a>
  <a href="https://lungvision-ai-backend-production.up.railway.app/health">
    <img src="https://img.shields.io/badge/API-Health%20Check-2E8B57?style=for-the-badge" alt="API health check" />
  </a>
</p>

<p align="center">
  <a href="https://lungvision-ai-clarity.lovable.app/">Live Application</a> ·
  <a href="https://lungvision-ai-backend-production.up.railway.app">Backend API</a> ·
  <a href="https://lungvision-ai-backend-production.up.railway.app/docs">API Docs</a> ·
  <a href="https://github.com/Rbolarinwa-DS">GitHub Profile</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-Model-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Model-EfficientNet--B0-111827" alt="EfficientNet-B0" />
  <img src="https://img.shields.io/badge/Explainability-Grad--CAM-6366F1" alt="Grad-CAM" />
  <img src="https://img.shields.io/badge/Docker-Container-2496ED?logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/Deployed%20on-Railway-0B0D0E?logo=railway&logoColor=white" alt="Railway" />
  <img src="https://img.shields.io/badge/Frontend-React%20%7C%20TypeScript-3178C6?logo=typescript&logoColor=white" alt="React and TypeScript" />
</p>

> **Medical disclaimer:** LungVision AI is an educational project, not a medical device. It does not diagnose, treat, or replace professional medical care or the judgment of a radiologist. In an emergency, contact your local emergency services immediately.

---

## Table of Contents

- [Live Demo and Screenshots](#live-demo-and-screenshots)
- [Project Overview](#project-overview)
- [The Problem](#the-problem)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [System Architecture](#system-architecture)
- [Dataset](#dataset)
- [Model Performance](#model-performance)
- [Technology Stack](#technology-stack)
- [Backend API](#backend-api)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Running with Docker](#running-with-docker)
- [Testing](#testing)
- [Safety, Scope, and Limitations](#safety-scope-and-limitations)
- [Current Project Status](#current-project-status)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Live Demo and Screenshots

**[Launch LungVision AI →](https://lungvision-ai-clarity.lovable.app/)**

A modern frontend connects to a Python backend that handles image upload, preprocessing, model inference, Grad-CAM explainability, and response delivery.

| Service | Link |
|---|---|
| Frontend | [lungvision-ai-clarity.lovable.app](https://lungvision-ai-clarity.lovable.app/) |
| Backend API | [lungvision-ai-backend-production.up.railway.app](https://lungvision-ai-backend-production.up.railway.app) |
| Health check | [/health](https://lungvision-ai-backend-production.up.railway.app/health) |

A reachable frontend does not guarantee that every backend dependency or model request is working.

### 1. Landing page

The landing page introduces LungVision AI and its focus on explainable chest X-ray analysis.

![LungVision AI landing page](docs/landing-page.png)

### 2. AI prediction report

The prediction page is the main experience: upload a chest X-ray and receive the model's disease predictions.

![LungVision AI prediction report](docs/prediction-page.png)

### 3. Grad-CAM explainability

The Grad-CAM view highlights the image regions that influenced the model's prediction, so the result is not a black box.

![LungVision AI Grad-CAM explainability](docs/gradcam-page.png)

### 4. Clinical report (mobile view)

The clinical report summarizes the analysis in a readable format, and the interface works on mobile devices.

<p align="center">
  <img src="docs/mobile-view.png" width="35%" alt="LungVision AI clinical report on mobile" />
</p>

---

## Project Overview

LungVision AI is an end-to-end deep learning application that automatically analyzes chest X-ray images to detect thoracic diseases, while explaining every prediction using **Grad-CAM**.

Rather than returning only a label, the backend runs an analysis pipeline. It receives the image, preprocesses it, classifies it with a transfer-learned EfficientNet-B0 model, generates a Grad-CAM heatmap, and returns the predictions together with the explanation. The project demonstrates the complete machine-learning lifecycle, from dataset preparation and model training to deployment through FastAPI, Docker, Railway, and a modern frontend.

**The project combines:**

- **Computer vision** to analyze frontal chest X-ray images
- **Transfer learning** with EfficientNet-B0 for disease classification
- **Explainable AI** with Grad-CAM to show which regions influenced a prediction
- **Data augmentation** with Albumentations during training
- **Backend engineering** with a FastAPI REST service
- **Containerization** with Docker for a reproducible environment
- **Deployment** of a hosted frontend and a separately hosted backend
- **Clinical-style reporting** that presents results in a readable format

LungVision AI is designed as an **AI-assisted decision support system**, not a replacement for radiologists.

---

## The Problem

Chest X-ray interpretation is time-consuming and requires expert knowledge. Users and learners run into:

- Images that are hard to interpret without specialist training
- Predictions from AI tools that give a label but no reasoning
- Black-box models that are difficult to trust or question
- A gap between research notebooks and deployed, usable applications

A typical classifier returns a result without showing how it got there. LungVision AI sits between a raw model and a clinical tool: fast preliminary analysis with a visual explanation of where the model looked.

## Project Objectives

1. Provide rapid, preliminary analysis of frontal chest X-rays
2. Detect seven thoracic diseases with a transfer-learned deep learning model
3. Prioritize high recall to reduce the chance of missing clinically significant abnormalities
4. Explain each prediction with Grad-CAM heatmaps
5. Present results in a readable, clinical-style report
6. Provide a backend that can be tested, maintained, and extended
7. Demonstrate production-ready deployment of a medical AI application
8. Show how model training, APIs, containers, and a frontend fit together in one application

---

## Key Features

- **EfficientNet-B0 transfer learning:** A pretrained, efficient convolutional network fine-tuned for chest X-ray classification.
- **Explainable AI with Grad-CAM:** Heatmaps highlight the regions of the image that most influenced each prediction.
- **Seven thoracic diseases:** Atelectasis, Consolidation, Effusion, Infiltration, Mass, Nodule, and Pneumothorax.
- **High-recall design:** The model prioritizes recall to reduce the chance of missing clinically significant findings. This comes with lower precision, so many positive predictions may not be true findings.
- **FastAPI REST API:** The backend exposes the model over HTTP so the frontend and backend can be developed, tested, and deployed independently.
- **Dockerized deployment:** A Dockerfile provides a reproducible backend environment.
- **Railway-hosted backend:** The API is deployed separately from the frontend.
- **Modern responsive UI:** Built with React, TypeScript, Tailwind CSS, and Framer Motion, and works on mobile devices.
- **Clinical report generation:** Predictions and explanations are presented in a readable report format.

---

## How It Works

Each stage has a single responsibility.

1. **Upload:** The frontend sends the chest X-ray image to the backend API.
2. **Preprocess:** The image is resized to 224×224 and prepared for the model.
3. **Classify:** The EfficientNet-B0 model produces predictions for the seven supported diseases.
4. **Explain:** The Grad-CAM generator creates a heatmap showing the regions that influenced the prediction.
5. **Report:** The predictions and explanation are assembled into a clinical-style report.
6. **Deliver:** The backend returns the predictions and the Grad-CAM image path to the frontend.

---

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[React Frontend]
    B --> C[FastAPI Backend]

    C --> D[Image Upload Handler]
    D --> E[Image Preprocessing]

    E --> F[EfficientNet-B0 Model]

    F --> G[Disease Predictions]
    F --> H[Grad-CAM Generator]

    G --> I[Report Builder]
    H --> I

    I --> J[Clinical Report]
    H --> K[Grad-CAM Heatmap]

    J --> L[API Response]
    K --> L

    L --> B
    B --> A
```

*Logical overview. The implementation determines the exact order and dependencies.*

### Responsibilities

| Component | Responsibility |
|---|---|
| React frontend | Upload images and display predictions, heatmaps, and reports |
| FastAPI application | Expose functionality over HTTP |
| Image upload handler | Receive the chest X-ray file from the request |
| Image preprocessing | Resize the image to 224×224 and prepare it for the model |
| EfficientNet-B0 model | Classify the image across the seven supported diseases |
| Grad-CAM generator | Produce a heatmap of the regions that influenced the prediction |
| Report builder | Assemble predictions and explanations into a readable report |
| Docker | Package the backend for reproducible deployment |
| Railway | Host the backend API |

This separation makes component-level testing possible. It does not by itself make the system reliable or clinically safe.

---

## Dataset

**NIH ChestXray14**

- 112,120 frontal chest X-ray images
- Public dataset released by the National Institutes of Health (NIH)
- One of the largest publicly available chest X-ray datasets

For LungVision AI, the dataset was filtered to train on **seven thoracic diseases**:

| Disease |
|---|
| Atelectasis |
| Consolidation |
| Effusion |
| Infiltration |
| Mass |
| Nodule |
| Pneumothorax |

Images were resized to **224×224** and augmented using **Albumentations** before training.

---

## Model Performance

| Metric | Score |
|---|---|
| Macro F1 score | **0.4425** |
| Precision | **0.3352** |
| Recall | **0.7149** |
| Architecture | EfficientNet-B0 |
| Framework | PyTorch |

The model prioritizes **high recall** to reduce the chance of missing clinically significant thoracic abnormalities. The trade-off is lower precision, so the model flags more findings than are truly present. These scores describe performance on the project's evaluation data and do not establish clinical validity.

---

## Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Machine learning | PyTorch, Torchvision | Model training and inference |
| Machine learning | EfficientNet-B0 | Transfer-learned classification backbone |
| Machine learning | OpenCV, Albumentations | Image processing and augmentation |
| Machine learning | NumPy, Pandas | Data handling |
| Backend | Python, FastAPI, Uvicorn | API and orchestration |
| Backend | Pydantic | Request and response validation |
| Frontend | React, TypeScript, Tailwind CSS | Component-based, typed, styled interface |
| Frontend | Framer Motion | Interface animation |
| Frontend | Lovable | Development and hosting workflow |
| Deployment | Docker, Railway | Containerized backend and hosting |
| Tooling | Git, GitHub | Version control |

Check the repository's dependency files for exact versions.

---

## Backend API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/predict` | Upload a chest X-ray and receive predictions with a Grad-CAM image |

### Example prediction request

```http
POST /predict
Content-Type: multipart/form-data
```

```text
file = Chest X-ray image
```

### Example response

```json
{
  "predictions": {},
  "gradcam": "/gradcam/example.png"
}
```

The `predictions` object is shown empty here as a placeholder. It holds the model's results for the supported diseases.

### Try the deployed API

- [Backend root](https://lungvision-ai-backend-production.up.railway.app)
- [Health check](https://lungvision-ai-backend-production.up.railway.app/health)
- [Interactive API documentation](https://lungvision-ai-backend-production.up.railway.app/docs)

A successful health check confirms only what that endpoint tests. It does not verify that model inference or Grad-CAM generation is working.

---

## Project Structure

```text
LungVision-AI/
├── artifacts/
│   ├── best_model.pth             # Trained model weights
│   └── gradcam/                   # Generated Grad-CAM images
├── docs/                          # Screenshots and banner used in this README
├── src/                           # Application source code
├── Dockerfile                     # Backend container image
├── requirements.txt
├── README.md
└── render.yaml
```

---

## Getting Started

### Prerequisites

- Python 3.11 or a compatible version
- Git
- The trained model weights in `artifacts/best_model.pth`

Running the backend locally does not start the hosted frontend.

### 1. Clone the repository

```bash
git clone https://github.com/Rbolarinwa-DS/LungVision-AI.git
cd LungVision-AI
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Start the backend

```bash
python -m uvicorn src.api.main:app --reload
```

The backend runs locally at:

- Interactive docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

If startup fails, check the error message, dependency versions, and that the model weights are in the expected location.

---

## Running with Docker

The repository includes a `Dockerfile` for the backend.

```bash
docker build -t lungvision-ai .
docker run -p 8080:8080 lungvision-ai
```

The API is then available at `http://localhost:8080`.

---

## Testing

Because the pipeline has several stages, testing that the server starts is not enough. Priority areas:

- **Component tests:** preprocessing produces the expected image size, the model output has the expected shape, and Grad-CAM generation completes for a valid image.
- **API tests:** valid uploads succeed, malformed or missing files fail cleanly, and errors do not expose internal details.
- **Integration tests:** API to model, and model to Grad-CAM output, with infrastructure failures kept separate from logic failures.
- **Robustness tests:** unusual image sizes and formats, very low-quality images, and non-chest X-ray images, which the application does not currently reject.

Passing tests show only that the tested behavior works. They do not establish clinical validity.

---

## Safety, Scope, and Limitations

LungVision AI is built for **education, research, and demonstration, not diagnosis or treatment decisions.**

- **Educational use only:** It demonstrates explainable medical AI. It is not a medical device and is not a substitute for professional medical diagnosis.
- **Frontal chest X-rays only:** Other views and imaging types are not supported.
- **Seven diseases only:** The model detects exactly seven thoracic diseases and cannot detect anything outside that list.
- **No image validation yet:** The application does not currently reject non-chest X-ray images, so unsuitable images can still produce predictions.
- **No DICOM support:** Standard image files only.
- **Precision trade-off:** The model favors recall, so many positive predictions may be false alarms.
- **Explanations are not proof:** Grad-CAM shows where the model looked, not that it reasoned correctly. A highlighted region is not a confirmed finding.
- **Not clinically validated:** This is an engineering and AI project. Any real-world healthcare use would need clinical review, safety evaluation, privacy and security assessment, and regulatory analysis.

Always consult qualified medical personnel before making healthcare decisions.

---

## Current Project Status

| Area | Status |
|---|---|
| Frontend | Deployed on Lovable |
| Python API | Deployed on Railway |
| Model | EfficientNet-B0, trained on seven NIH ChestXray14 labels |
| Explainability | Grad-CAM heatmaps |
| Containerization | Dockerfile included |
| Clinical report generation | Implemented |
| Chest X-ray validator | Planned (see roadmap) |
| Clinical validation | Not established |
| Production medical readiness | Not claimed |

This table describes the documented state of the project, not a live check of every service.

---

## Future Improvements

### ✅ Version 1.0

- End-to-end deployment
- EfficientNet-B0 classification
- Grad-CAM explainability
- Railway backend
- Docker support
- Responsive frontend

### 🚀 Version 2.0

1. **Chest X-ray validator:** Reject non-chest X-ray images before analysis.
2. **DICOM support:** Accept medical imaging files directly.
3. **PDF clinical report export:** Download the report as a document.
4. **Confidence calibration:** Make model scores better reflect real likelihoods.
5. **Out-of-distribution detection:** Flag images unlike the training data.
6. **User authentication:** Add accounts and access control.
7. **Patient dashboard:** View and manage past analyses.
8. **Performance improvements:** Better accuracy, speed, and precision.

---

## Author

**Built by Rahman-Bolarinwa**, Machine Learning Engineer and Data Scientist, building practical AI solutions from research to deployment.

- GitHub: [@Rbolarinwa-DS](https://github.com/Rbolarinwa-DS)
- Repository: [LungVision-AI](https://github.com/Rbolarinwa-DS/LungVision-AI)
- Live project: [LungVision AI](https://lungvision-ai-clarity.lovable.app/)

---

## Disclaimer

LungVision AI is an educational software project, intended for **educational, research, and demonstration purposes only.** It is not intended to diagnose, prevent, treat, or cure any disease, and it does not replace licensed healthcare professionals or clinical judgment.

Information from the application may be inaccurate or incomplete. Do not delay seeking professional care because of something the application says. Always consult qualified medical personnel before making healthcare decisions. In a medical emergency, contact local emergency services immediately.

---

## Support

If you found this project useful, consider giving it a **Star ⭐**. It helps support the project and motivates future development.

---

<p align="center">
  <strong>LungVision AI</strong><br />
  Making chest X-ray analysis easier to explore, understand, and question.
</p>