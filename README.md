<div align="center">

<img src="docs/images/vamos-logo.png" alt="VAMOS Logo" width="280" />

# VAMOS — Video Analysis & Match Observation System

**End-to-End AI Football Analytics from a Single Tactical Camera**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://docs.ultralytics.com/)
[![Angular](https://img.shields.io/badge/Angular-19-DD0031?style=for-the-badge&logo=angular&logoColor=white)](https://angular.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Modal GPU](https://img.shields.io/badge/Cloud%20GPU-Modal%20A10G-7C3AED?style=for-the-badge)](https://modal.com/)

*Transform raw football match footage into annotated tactical video, real-world pitch coordinates, heatmaps, pass & shot networks, Expected Goals (xG), player kinematics, goal highlight clips, and downloadable PDF match reports — with zero GPS vests or stadium sensor rigs.*

</div>

> [!WARNING]
> **Public Showcase — Protected Source Code:** This repository contains the public overview, architecture, and visual results for **VAMOS**. The source code and trained model weights are kept private. For more information, a technical walkthrough, or permission to view the source code, please contact **[karim.moh.sayed@gmail.com](mailto:karim.moh.sayed@gmail.com)**.

---

<div align="center">

<img src="docs/images/annotated-output.png" alt="VAMOS Annotated Match Output" width="100%" />

*Real-time annotated match output: tracked player IDs, team-colored rings, live player speeds (km/h), a 1/10-scale 2D tactical minimap, and a live possession bar.*

</div>

---

## Why VAMOS?

Professional football clubs rely on multi-camera optical tracking rigs and wearable GPS/IMU vests that cost tens of thousands of dollars—putting objective tactical and physical analytics out of reach for amateur clubs, academies, and independent analysts.

**VAMOS** bridges that gap. Feed it a single broadcast or tactical-angle match video, and the pipeline automatically:
- **Detects & tracks** all 22 players, goalkeepers, referees, and the ball across occlusions.
- **Projects pixel coordinates onto a FIFA-standard 105m × 68m pitch** using 32-point stadium keypoint calibration and smoothed homography.
- **Separates teams** via an unsupervised Convolutional Autoencoder (CAE) + K-Means clustering in 128-D latent space.
- **Detects match events** (passes, shots, goals, tackles/fouls, corners, throw-ins) and computes **Expected Goals (xG)**, **player speeds**, **possession**, and **Man of the Match** ratings.
- **Delivers a full-stack web experience** powered by **Angular 19**, **FastAPI**, and **Modal serverless A10G GPUs**, complete with HTTP Range video streaming, 40-second goal highlight reels, and one-click **PDF match reports**.

---

## Tactical Analytics Showcase

Every match generates team-level and per-player spatial visualizations mapped directly into real-world pitch coordinates (meters):

| Positional Heatmap | Pass Network Map | Shot Map & xG |
| :---: | :---: | :---: |
| <img src="docs/images/heatmap-team1.png" alt="Team 1 Heatmap" width="100%" /> | <img src="docs/images/pass-map-team1.png" alt="Team 1 Pass Map" width="100%" /> | <img src="docs/images/shot-map-team2.png" alt="Team 2 Shot Map" width="100%" /> |
| *Kernel density occupation across the 105m × 68m pitch* | *Completed passes (blue) vs. intercepted passes (red)* | *On-target vs. off-target/blocked shots with xG scoring* |

---

## System Architecture

VAMOS is structured into four decoupled layers—from chunked video ingestion in the browser to GPU-accelerated computer vision, rule/ML event extraction, and interactive report generation.

<div align="center">
  <img src="docs/images/system-architecture.png" alt="VAMOS 4-Layer System Architecture" width="90%" />
</div>

### Core Pipeline Modules

#### 1. Detection, Tracking & Identity Consolidation
- **Object Detection (`YOLOv8-Large`, FP16):** Batch-processes frames (batch size 128) to detect `player`, `goalkeeper`, `referee`, and `ball`.
- **Multi-Object Tracking (`ByteTrack`):** Maintains frame-to-frame player and referee IDs.
- **Dedicated Ball State Machine:** Combines velocity extrapolation with a spatial distance gate to prevent *"shoe hijacking"* (false ball assignments to nearby boots) and bridge short occlusions.
- **Tracklet Stitching (`PlayerIdentityManager`):** Post-processes broken track fragments using cosine similarity on CAE appearance embeddings, spatial proximity, temporal gaps, and speed plausibility to consolidate identities into a canonical 22-player roster.

#### 2. Field Localization & Perspective Transform
- **32-Keypoint Stadium Calibration:** A `YOLOv8-Pose` model detects 32 FIFA-standard pitch landmarks (penalty arcs, center circle, corners, goalposts) every 10 frames with forward-fill.
- **Smoothed Homography:** Estimates a 3×3 perspective matrix $H$ via OpenCV `findHomography` with **RANSAC** outlier rejection, stabilized with an Exponential Moving Average ($\alpha = 0.5$) and per-player coordinate EMA filtering to eliminate camera-pan jitter.

<div align="center">
  <img src="docs/images/pitch-keypoints.png" alt="32-Point FIFA Pitch Calibration" width="75%" />
</div>

#### 3. Deep Learning Team Assignment
- **Two Assignment Modes:** Fast **HSV K-Means** for high-contrast kits, or **CAE Latent K-Means** for challenging lighting and similar jersey colors.
- **Convolutional Autoencoder (`Keras`):** Extracts an ultra-tight torso crop (15%–55% height, 30%–70% width) resized to 64×64 RGB, encodes it into a **128-dimensional latent vector**, and clusters into Team 1 / Team 2 / Referee outliers.
- **5-Frame Stability Voting:** Prevents label flickering during partial occlusions by requiring 5 consecutive agreeing votes before switching a track's team.

<div align="center">
  <img src="docs/images/cae-pipeline.png" alt="Convolutional Autoencoder Team Assignment Pipeline" width="85%" />
</div>

#### 4. Event Detection, Kinematics & Scoring
- **Passes:** State machine (`POSSESSION → MOTION → COMPLETED / INTERCEPTED`) driven by ball-to-player proximity and ball velocity thresholds.
- **Shots & Expected Goals (xG):** Detects attacking-third shots via speed, direction, and zone filters; classifies `ON_TARGET` vs. `OFF_TARGET` and predicts **xG** using a Logistic Regression model trained on **StatsBomb** open data.
- **Goals & Highlights:** Identifies goals via post-goal kickoff formation checks (≥ 55% of each team positioned on their own half simultaneously, with a 60s cooldown) and slices **40-second highlight clips**.
- **Tackles & Fouls:** Combines kinematic contact detection (`XGBoost` event classifier) with a **Keras CNN** to distinguish clean tackles from fouls.
- **Set Pieces:** Detects corners and throw-ins from ball proximity to boundary keypoints and placement stability.
- **Speed & Possession:** Computes real-world velocity (km/h) from metric displacements with 5-frame EMA smoothing and physical speed caps (40 km/h players, 150 km/h ball), alongside sticky possession tracking.
- **Man of the Match:** Composite player rating weighted by goals ($\times 10$), shots on target ($\times 2$), completed passes ($\times 0.3$), tackles won ($\times 1.5$), and card penalties.

---

## Web Platform Showcase

Built with **Angular 19**, **FastAPI**, and **Modal**, the web interface handles multi-gigabyte match videos reliably via **1 MB sequential chunked uploads**, live job status polling, **HTTP 206 Range streaming** for smooth video scrubbing, and client-side **jsPDF** report exports.

<details open>
<summary><strong>Click to view Web Application Screenshots</strong></summary>

| Landing Page | Chunked Video Upload |
| :---: | :---: |
| <img src="docs/images/ui-landing.png" alt="VAMOS Landing Page" width="100%" /> | <img src="docs/images/ui-upload.png" alt="Video Upload Page" width="100%" /> |
| **Live Analysis Queue** | **Full-Time Match Comparison** |
| <img src="docs/images/ui-processing.png" alt="Processing Queue" width="100%" /> | <img src="docs/images/ui-match-stats.png" alt="Match Statistics" width="100%" /> |
| **Per-Player Breakdown** | **Man of the Match & Goal Highlights** |
| <img src="docs/images/ui-player-analytics.png" alt="Player Analytics" width="100%" /> | <img src="docs/images/ui-motm.png" alt="Man of the Match" width="100%" /><br/><img src="docs/images/ui-highlights.png" alt="Goal Highlights" width="100%" /> |

</details>

---

## Tech Stack & Models

| Component | Technology / Model | Purpose |
| :--- | :--- | :--- |
| **Object Detection** | YOLOv8-Large (PyTorch, FP16) | Player, goalkeeper, referee & ball detection |
| **Multi-Object Tracking** | ByteTrack + Tracklet Stitching | Consistent player IDs across occlusions |
| **Pitch Calibration** | YOLOv8-Pose (32 Keypoints) + RANSAC Homography | Real-world 105m × 68m field projection |
| **Team Classification** | Convolutional Autoencoder (Keras) + K-Means | 128-D jersey embeddings & team clustering |
| **Tackle & Foul Detection** | XGBoost + Keras CNN | Kinematic tackle detection & foul classification |
| **Expected Goals (xG)** | Logistic Regression (scikit-learn) | Shot quality prediction trained on StatsBomb data |
| **Backend & Cloud GPU** | FastAPI + Modal Serverless (NVIDIA A10G) | Chunked upload, GPU inference, HTTP 206 streaming |
| **Frontend & Reports** | Angular 19 + jsPDF | Interactive match dashboard & PDF report export |

---

## Source Code Access

This repository is a **README-only public showcase** for protected code.  
If you are a recruiter, hiring manager, or reviewer and would like more information or permission to view the full source code, please reach out to:

**Contact:** [karim.moh.sayed@gmail.com](mailto:karim.moh.sayed@gmail.com)

---

## Team

Developed as a **Bachelor of Science Graduation Project** in the **Department of Computer Engineering (Credit Hour System)**, **Faculty of Engineering, Cairo University** (*CUFE-STEP 2026*).

- **Asser Tamer Mohamed** — [asser.kamel04@eng-st.cu.edu.eg](mailto:asser.kamel04@eng-st.cu.edu.eg)
- **Karim Mohamed Sayed** — [karim.ahmed03@eng-st.cu.edu.eg](mailto:karim.ahmed03@eng-st.cu.edu.eg)
- **Youssef Ayman Abdelhakam** — [Youssef.Abdelhakam03@eng-st.cu.edu.eg](mailto:Youssef.Abdelhakam03@eng-st.cu.edu.eg)
- **Youssef Ayman Yousry** — [yusuf.yosry03@eng-st.cu.edu.eg](mailto:yusuf.yosry03@eng-st.cu.edu.eg)
