# 🏓 PickleBallVisualizer — Run Accuracy & Performance Report

> **Last Updated**: `2026-12-28 14:51:25`  
> **Total Pipeline Runs Recorded**: `1`  
> **Output Guide & Telemetry Specification**: See [`OUTPUT_EXPLANATION.md`](../../docs/reference/OUTPUT_EXPLANATION.md) for full visual overlay and JSON schema definitions.

---

## 🎯 Latest Execution Summary (`5_sec.webm`)

| Metric | Result | Benchmark Target | Status |
| :--- | :--- | :--- | :--- |
| **Clip Name** | `5_sec.webm` | — | — |
| **Resolution & Video FPS** | `1336x746` @ `30.3 FPS` | — | — |
| **Frames Processed** | `126` frames | Full Rally | ✅ Analyzed |
| **Inference Throughput** | **`2.54 FPS`** | >= 30 FPS (Real-Time) | ⚠️ Offline (< 30 FPS) |
| **Ball Detection Rate** | **`99.2%`** (125 frames) | >= 85% Sustained | ✅ Target Met |
| **Active Players Tracked** | **`4.0 / 4.0`** | 4.0 Players (Doubles) | ✅ Locked (4/4) |
| **4-Corner Homography Fit Residual** | **`0.0000 ft`** | < 0.05 ft Corner Fit | ✅ 4-Corner Fit Converged |

### Generated Outputs for Latest Run:
- 📊 **Structured JSON Telemetry**: [`output-JSON/5_sec_base_telemetry.json`](output-JSON/5_sec_base_telemetry.json)
- 🎥 **Visual Overlay MP4**: [`5_sec.mp4`](5_sec.mp4)

---

## 📜 Historical Execution Ledger (All Runs)

| Run | Timestamp | Clip Name | Res | Frames | Ball Detect % | Players / 4 | 4-Corner Fit Residual (ft) | FPS | Outputs |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| #1 | `2026-12-28 14:51:25` | **5_sec.webm** | 1336x746 | 126 | **99.2%** (125f) | 4.0 / 4.0 | ✅ 0.0000 | 2.5 | [JSON](output-JSON/5_sec_base_telemetry.json) |

---

## 💡 How to Read the Metrics

1. **Ball Detection Rate (%)**: Percentage of video frames where the ball was localized and verified with velocity gating. Higher is better (Target: >=85%).
2. **Players / 4.0**: Mean active player count inside the court envelope. A score of 3.9 to 4.0 indicates zero lost player slots across the rally.
3. **4-Corner Homography Fit Residual (ft)**: Reprojection residual of the 4-point planar homography fit (0 DOF -> ~0.0000 ft when corners converge). Independent line-call accuracy requires held-out interior court line landmarks.
4. **Auto-Update**: This document is automatically refreshed on every video execution by `run_base.py`.
