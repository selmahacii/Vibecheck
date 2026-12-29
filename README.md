# Vibecheck

Reads a face through the camera and estimates mood, attention, stress and fatigue.

<img src=".github/assets/poster.svg" width="100%" alt="Vibecheck. Reads a face through the camera and estimates mood, attention, stress and fatigue. The camera sends images to the program. It finds the face, its key points and the blinks. Seven emotions and the eyes are combined into four gauges.">

## How it works

1. The camera sends images to the program.
2. It finds the face, its key points and the blinks.
3. Seven emotions and the eyes are combined into four gauges.

## What is inside

- Emotion model trained on 48 × 48 images (FER2013)
- Blink detection by eye opening
- Live dashboard

## Good to know

An experiment. The gauges are estimates, not a medical or psychological opinion. Ask people before filming them.

## Run it

```bash
pip install -r vibe-check/requirements.txt
cd vibe-check
uvicorn app.main:app --reload

# dashboard, from the root
npm install
npm run dev        # http://localhost:3005
```

These commands come from the project files. They have not been tested again for this page.

## Built with

PyTorch, FastAPI, MediaPipe, Next.js.

## Licence

See [LICENSE](LICENSE).

---

Made by [Selma Haci](https://github.com/selmahacii).
