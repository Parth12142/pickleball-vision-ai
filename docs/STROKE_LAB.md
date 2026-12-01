# Stroke Lab

Start the local server from the project root:

```bash
python scripts/serve_coach.py --port 8765
```

Open `http://localhost:8765/stroke-coach.html`. Select a short, single-player MP4 or WEBM, choose the stroke, camera view and hitting hand, and analyze. The video is processed locally in a temporary directory; the report can be downloaded from the page. The local YOLO pose weights must be present at `weights/yolo26n-pose.pt`.

For a CLI report and optional annotated preview:

```bash
python run_coach.py --clip clips/your_clip.mp4 --stroke forehand --view side --hand right
python -m unittest pbbase.tests.test_coach
```

The first ten frames are assumed to be a ready stance. Contact is a wrist-speed peak estimate, not verified paddle-ball impact. Angles and ratios are projected 2D estimates and perspective can distort them. Reference thresholds are exploratory, not validated coaching standards. The lead leg is inferred from hand and stroke and may be wrong for an open stance. Reports flag measurements where these limitations affect interpretation. Recovery time and 3D lifting are not implemented; no ball verification is performed. The CLI preview uses OpenCV's MP4 codec, whose browser compatibility depends on the system. This version uses built-in reference ranges rather than the proposed YAML configuration.
