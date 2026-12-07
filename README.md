# PixSafe: AI Safety Monitoring for Industrial Sites

PixSafe uses a camera and AI to spot **missing helmets**, **missing safety vests** and **danger-zone entry** on construction sites and in small factories. It alerts the supervisor and keeps a record of every violation with a photo, time and type.

Built for the Hexart.in Innovation Cohort (HX-174), CMR Institute of Technology, Hyderabad.

## The problem

Workers on construction sites and in small factories face injury every day, and one supervisor cannot watch every worker and every area at once. India's registered factories reported an average of 1,109 deaths and over 4,000 injuries a year in 2017-2020 (DGFASLI data reported by IndiaSpend). Experts say the real numbers are higher. These figures cover all accident causes, not only missing protective equipment.

## The solution

A low-cost system for small sites that runs on an ordinary laptop and webcam:

1. **Camera** watches the work area (webcam or video file).
2. **AI** (a fine-tuned YOLO11 model) finds people, helmets and vests.
3. **Rules** flag a missing helmet, a missing vest, or a person inside a yellow danger zone.
4. **Alert and record** saves a photo, time and type to a dashboard.

PixSafe supports a safety officer. It does not replace one.

## Features

- **Live detection** with a webcam or an uploaded video file
- **Photo check** for one or many photos, with a PPE compliance percentage
- **Dashboard** with filters, an alerts-over-time chart, risk points, saved snapshots and CSV download
- Adjustable confidence, danger zone, alert delay and cooldown
- Privacy by design: it detects equipment and position only and does not recognise faces

## Model results

Tested on 60 images the model had never seen.

| Class | Precision | Recall | mAP50 |
|---|---|---|---|
| All classes | 0.734 | 0.573 | 0.619 |
| Hardhat | 0.957 | 0.655 | 0.782 |
| NO-Hardhat | 0.598 | 0.472 | 0.386 |
| Safety Vest | 0.614 | 0.652 | 0.674 |
| NO-Safety Vest | 0.799 | 0.467 | 0.580 |
| Person | 0.701 | 0.621 | 0.674 |

## Known limitations

- Works best when workers are close to the camera and clearly visible
- Distant or small people are often missed
- "NO-Hardhat" is the weakest class
- Hanging gear or unusual objects can cause false alerts
- The model can give mixed labels for one person when unsure
- A human supervisor must confirm every alert

## Run it

You need Python 3.10 or newer, a webcam (for live detection) and `best.pt` in the same folder as `app.py`.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
python -m streamlit run app.py
```

The website opens at `http://localhost:8501`.

On Windows, live detection uses the DirectShow camera backend. If the camera does not open, close other apps that use it and change the camera number in the sidebar settings.

Hosted versions such as Streamlit Community Cloud cannot use your webcam. Photo check, video upload and the dashboard still work there.

## Project files

| File | Purpose |
|---|---|
| `app.py` | The website: home, live detection, photo check, dashboard, about |
| `best.pt` | The fine-tuned YOLO11 model |
| `detect.py` | Simple live detection in an OpenCV window |
| `dashboard.py` | Original standalone dashboard |
| `upload.py` | Original standalone photo-check page |
| `requirements.txt` | Python packages |

## Technology

Python, Ultralytics YOLO11 (nano), PyTorch, OpenCV, Streamlit, pandas, Roboflow and Google Colab.

## Data and credits

Trained on the [Construction Site Safety dataset](https://universe.roboflow.com/aaf11/construction-site-safety-wjquh) by AAF11 on Roboflow Universe, licensed CC BY 4.0. We used 517 images with 5 classes (Hardhat, NO-Hardhat, Safety Vest, NO-Safety Vest, Person).

Ultralytics YOLO is licensed under AGPL-3.0. Check the licence before any commercial use.

## Future scope

More training images (caps, empty gear, distance, crowds), a larger model, SMS or WhatsApp alerts, fire and smoke detection, and fall detection.
