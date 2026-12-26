# Real-Time Sign Language Alphabet Translator

A real-time webcam-based sign language fingerspelling translator built with **OpenCV**, **MediaPipe Hand Landmarker**, and a **scikit-learn MLP neural network**. It tracks 21 hand landmarks, normalizes coordinates relative to the wrist, classifies A–Z hand signs, assembles words using a hold timer, and speaks the output offline with `pyttsx3`.

## Tech Stack
- **Python 3.10+**
- **Computer Vision:** OpenCV, MediaPipe Tasks API (`HandLandmarker`)
- **Machine Learning:** scikit-learn (`StandardScaler` + `MLPClassifier`), NumPy, Pandas, Joblib
- **Text-to-Speech:** `pyttsx3` (offline)

## Project Structure
```text
sign-language-translator/
├── data/
│   └── keypoints.csv          # Normalized 21-point hand landmark dataset
├── models/
│   ├── asl_classifier.pkl     # Trained MLP pipeline
│   └── hand_landmarker.task   # MediaPipe hand landmark model
├── collect_data.py            # Webcam auto-burst landmark recorder
├── train_model.py             # Model training & evaluation script
├── inference.py               # Real-time webcam translator + TTS
└── requirements.txt           # Project dependencies
```

## Setup & Usage

1. **Clone the repository**
   ```bash
   git clone https://github.com/rajnandinibaruah26/sign-language-translator.git
   cd sign-language-translator
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the live translator**
   ```bash
   python inference.py
   ```

## Live Inference Controls
- **Hold a sign (~1.2s):** Append predicted letter to text
- **`SPACE`:** Add a space
- **`BACKSPACE`:** Delete last character
- **`ENTER`:** Speak assembled sentence aloud
- **`C`:** Clear text
- **`ESC`:** Quit
## Live Video Call Captions (Google Meet, Zoom & Teams)
`inference.py` outputs a dedicated **`Sign Language Call Feed`** window with semi-transparent subtitle overlays alongside your local control HUD:
1. Run `python inference.py`.
2. In **OBS Studio**, add **Window Capture** → select `[python.exe]: Sign Language Call Feed` → press `Ctrl + F` to fit to screen.
3. Click **Start Virtual Camera** in OBS.
4. Select **`OBS Virtual Camera`** as your camera in Google Meet, Zoom, or Microsoft Teams.

Use **`S`** to toggle the hand skeleton overlay on the call and **`B`** to toggle call captions on/off.

## Retraining on Custom Signs
```bash
python collect_data.py   # Press A-Z once to capture 100-frame bursts
python train_model.py    # Retrain and overwrite models/asl_classifier.pkl
```

## Planned Updates
- Browser-based live demo deployed on GitHub Pages using MediaPipe Web and exported model weights.