# Clip Lab uploads

Open **latest** for the newest upload, or **latest-completed** for the last video that finished rendering. Each upload has its own folder named with local time, the original filename when available, and Clip Lab's upload ID. Uploading the same file twice creates two folders.

- `input.mp4`, `input.mov` or `input.webm` opens the uploaded recording.
- `output.mp4` opens the video with the scoreboard.
- `score_review.json` contains the score, calls and review decisions.
- `telemetry.json` contains the frame-by-frame detections.

An upload waiting for analysis has only an input. The links follow the current files in `clips/`, `outputs/` and `output-JSON/`, including saved score corrections. Editing a linked file changes the original. These folders stay local and are excluded from Git.
