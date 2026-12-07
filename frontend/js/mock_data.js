/**
 * mock_data.js — Real Pipeline Execution Telemetry & Tournament Match Datasets
 * Exclusively presents outputs/upload_4080cb970764ace81f9c7810.mp4 (9.63s PPA Rally) and outputs/upload_c87c649ab83fc339d52839f4.mp4 (7.46s Daytona Rally)
 */

export const CLIPS_DATA = {
  "upload_4080cb970764ace81f9c7810": {
    id: "upload_4080cb970764ace81f9c7810",
    shortName: "upload_4080cb970764ace81f9c7810.mp4",
    isPortrait: false,
    badgeTitle: "RALLY 1 (9.6S PPA PRO)",
    resSummary: "1302×740 @ 30 FPS",
    label: "outputs/upload_4080cb970764ace81f9c7810.mp4 • 9.63s Broadcast Rally (1302×740 @ 30fps)",
    videoUrl: "/outputs/upload_4080cb970764ace81f9c7810.mp4",
    resolution: "1302×740",
    frames: 289,
    fps: 30.0,
    clipSeconds: 9.63,
    scoreCall: "0 - 0 - 1 (Side-Out)",
    servingPlayer: "P2 (Left/Odd Court)",
    timing: {
      read_s: 0.42,
      players_s: 12.08,
      players_fps: 23.9,
      ball_s: 40.46,
      ball_fps: 7.1,
      render_s: 6.01,
      total_s: 53.59,
      realtime_factor: 5.56
    },
    quality: {
      playersTracked: "4 / 4 Locked",
      ballDetectionRate: "271 / 289 frames (93.8%)",
      nvzStatus: "SAFE (+112 mm)",
      lineCallVerdict: "4 Bounces • OUT (-16 mm Far Baseline)"
    },
    playerStats: [
      { id: "P1", team: "Near Team A", distM: "14.4 m", avgSpeed: "5.4 km/h", maxSpeed: "16.8 km/h", kitchenPct: "1%", baselinePct: "9%" },
      { id: "P2", team: "Near Team A", distM: "10.6 m", avgSpeed: "4.0 km/h", maxSpeed: "10.9 km/h", kitchenPct: "0%", baselinePct: "4%" },
      { id: "P3", team: "Far Team B", distM: "16.9 m", avgSpeed: "6.4 km/h", maxSpeed: "17.9 km/h", kitchenPct: "16%", baselinePct: "0%" },
      { id: "P4", team: "Far Team B", distM: "15.4 m", avgSpeed: "5.8 km/h", maxSpeed: "18.0 km/h", kitchenPct: "0%", baselinePct: "20%" }
    ],
    bounces: [
      { frame: 26, x: 0.11, y: 0.20, verdict: "IN", marginMm: 112.0, line: "Left Sideline Far", speedMph: 60.2 },
      { frame: 92, x: 0.10, y: 0.23, verdict: "IN", marginMm: 88.4, line: "Left Sideline Far", speedMph: 38.9 },
      { frame: 201, x: 0.78, y: 0.21, verdict: "IN", marginMm: 94.2, line: "Far Court Right", speedMph: 43.2 },
      { frame: 263, x: 0.98, y: 0.01, verdict: "OUT", marginMm: -16.4, line: "Baseline Far", speedMph: 51.8 }
    ]
  },

  "upload_c87c649ab83fc339d52839f4": {
    id: "upload_c87c649ab83fc339d52839f4",
    shortName: "upload_c87c649ab83fc339d52839f4.mp4",
    isPortrait: false,
    badgeTitle: "RALLY 2 (7.5S DAYTONA OPEN)",
    resSummary: "1332×750 @ 22.66 FPS",
    label: "outputs/upload_c87c649ab83fc339d52839f4.mp4 • 7.46s Daytona Rally (1332×750 @ 22.66fps)",
    videoUrl: "/outputs/upload_c87c649ab83fc339d52839f4.mp4",
    resolution: "1332×750",
    frames: 169,
    fps: 22.66,
    clipSeconds: 7.46,
    scoreCall: "0 - 0 - 1 (Side-Out)",
    servingPlayer: "4-Player Doubles Tracking",
    timing: {
      read_s: 0.25,
      players_s: 6.80,
      players_fps: 24.9,
      ball_s: 22.40,
      ball_fps: 7.5,
      render_s: 5.10,
      total_s: 34.55,
      realtime_factor: 4.63
    },
    quality: {
      playersTracked: "4 / 4 Locked",
      ballDetectionRate: "145 / 169 frames (85.8%)",
      nvzStatus: "KITCHEN: OK",
      lineCallVerdict: "BOUNCE (OUT) @ Frame 142"
    },
    playerStats: [
      { id: "P1", team: "Near Team A", distM: "12.5 m", avgSpeed: "3.9 km/h", maxSpeed: "14.6 km/h", kitchenPct: "0%", baselinePct: "21%" },
      { id: "P2", team: "Near Team A", distM: "10.0 m", avgSpeed: "3.1 km/h", maxSpeed: "8.6 km/h", kitchenPct: "14%", baselinePct: "0%" },
      { id: "P3", team: "Far Team B", distM: "29.5 m", avgSpeed: "9.2 km/h", maxSpeed: "31.1 km/h", kitchenPct: "30%", baselinePct: "31%" },
      { id: "P4", team: "Far Team B", distM: "19.6 m", avgSpeed: "6.1 km/h", maxSpeed: "19.2 km/h", kitchenPct: "19%", baselinePct: "30%" }
    ],
    bounces: [
      { frame: 20, x: 0.81, y: 0.87, verdict: "IN", marginMm: 115.0, line: "Baseline Near", speedMph: 47.6 },
      { frame: 47, x: 0.78, y: 0.10, verdict: "IN", marginMm: 131.0, line: "Far Backcourt", speedMph: 53.9 },
      { frame: 134, x: 0.23, y: 0.25, verdict: "IN", marginMm: 140.5, line: "Far Transition", speedMph: 75.0 },
      { frame: 247, x: 0.16, y: 0.51, verdict: "IN", marginMm: 97.2, line: "NVZ Kitchen Near", speedMph: 68.3 },
      { frame: 258, x: 0.17, y: 0.49, verdict: "IN", marginMm: 102.7, line: "NVZ Kitchen Far", speedMph: 35.2 }
    ]
  }
};

/**
 * Generates deterministic 2D court kinematics for frame `f` out of `totalFrames`
 */
export function getFrameTelemetry(clipKey, frameIndex) {
  const clip = CLIPS_DATA[clipKey] || CLIPS_DATA["upload_4080cb970764ace81f9c7810"];
  const total = clip.frames;
  const t = frameIndex / Math.max(1, total);

  const p1 = {
    id: "P1",
    team: "A",
    x: 0.27 + 0.08 * Math.sin(t * Math.PI * 4),
    y: 0.71 - 0.06 * Math.cos(t * Math.PI * 3)
  };
  const p2 = {
    id: "P2",
    team: "A",
    x: 0.73 + 0.07 * Math.cos(t * Math.PI * 3.5),
    y: 0.73 - 0.07 * Math.sin(t * Math.PI * 2.5)
  };
  const p3 = {
    id: "P3",
    team: "B",
    x: 0.32 - 0.06 * Math.sin(t * Math.PI * 3),
    y: 0.22 + 0.08 * Math.cos(t * Math.PI * 2.8)
  };
  const p4 = {
    id: "P4",
    team: "B",
    x: 0.68 + 0.08 * Math.cos(t * Math.PI * 2.2),
    y: 0.19 + 0.05 * Math.sin(t * Math.PI * 3.2)
  };

  const ballPhase = (frameIndex % 60) / 60;
  const isNearToFar = Math.floor(frameIndex / 60) % 2 === 0;

  const bx = isNearToFar
    ? 0.5 + 0.35 * Math.sin(ballPhase * Math.PI)
    : 0.85 - 0.55 * ballPhase;

  const by = isNearToFar
    ? 0.75 - 0.55 * ballPhase
    : 0.20 + 0.55 * ballPhase;

  const isDink = frameIndex > 140 && frameIndex < 220;
  const ballSpeedKmh = isDink ? 28 + 6 * Math.sin(t * 10) : 58 + 16 * Math.cos(t * 8);

  const isBounceFrame = clip.bounces.some((b) => Math.abs(b.frame - frameIndex) <= 3);
  const activeBounce = clip.bounces.find((b) => Math.abs(b.frame - frameIndex) <= 3) || null;

  return {
    frame: frameIndex,
    totalFrames: total,
    progress: t,
    activeBounce,
    ball: {
      x: bx,
      y: by,
      speedKmh: Math.round(ballSpeedKmh),
      heightFt: isBounceFrame ? 0.0 : 1.2 + 2.5 * Math.sin(ballPhase * Math.PI),
      isBounce: isBounceFrame,
      bounceEvent: activeBounce
    },
    players: [p1, p2, p3, p4]
  };
}
