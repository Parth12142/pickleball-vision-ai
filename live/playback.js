import { MotionTracker } from './motion.js';

const INITIAL_DELAY_MS = 600;
const MAX_DELAY_MS = 1000;
const MAX_BYTES = 160 * 1024 * 1024;
const MAX_FRAMES = 48;

// One instance per uninterrupted run. A model response belongs to a single
// captured frame. Once that frame leaves the queue, a late response expires.
export class BufferedPlayback {
  constructor(video, readImage, detect, present, finish, fail) {
    this.video = video;
    this.readImage = readImage;
    this.detect = detect;
    this.present = present;
    this.finish = finish;
    this.fail = fail;
    this.tracker = new MotionTracker();
    this.queue = [];
    this.delay = INITIAL_DELAY_MS;
    this.capacity = Math.min(MAX_FRAMES, Math.floor(MAX_BYTES / (4 * video.videoWidth * video.videoHeight)));
    this.lastCapture = -Infinity;
    this.busy = false;
    this.stopped = false;
  }

  start() {
    this.frameId = this.video.requestVideoFrameCallback(this.capture);
    this.animation = requestAnimationFrame(this.paint);
  }

  stop() {
    this.stopped = true;
    this.video.cancelVideoFrameCallback(this.frameId);
    cancelAnimationFrame(this.animation);
    this.queue.length = 0;
  }

  capture = (now, metadata) => {
    if (this.stopped) return;
    this.frameId = this.video.requestVideoFrameCallback(this.capture);
    // At high resolutions thin display frames uniformly instead of allowing
    // the frame store to grow. The detector always receives native pixels.
    if (this.queue.length >= this.capacity ||
        now - this.lastCapture < this.delay / (this.capacity - 1)) return;
    let image;
    try {
      image = this.readImage();
    } catch (error) {
      this.fail(error);
      return;
    }
    if (!image) return;
    this.lastCapture = now;
    const frame = { image, time: metadata.mediaTime, captured: now };
    this.queue.push(frame);
    if (!this.busy) {
      this.busy = true;
      frame.pending = true;
      this.detect(frame).then(result => {
        if (!this.stopped && !frame.presented) frame.detection = result;
        frame.pending = false;
        this.busy = false;
      }).catch(this.fail);
    }
  };

  paint = now => {
    if (this.stopped) return;
    let latest;
    while (this.queue.length && now - this.queue[0].captured >= this.delay) {
      // Allow brief inference spikes, but never let a slow worker stall video.
      if (this.queue[0].pending && this.delay < MAX_DELAY_MS) {
        this.delay += 100;
        break;
      }
      const frame = this.queue.shift();
      frame.presented = true;
      if (!frame.detection && document.querySelector('#sync').checked) continue;
      const result = this.tracker.update(frame);
      latest = { frame, result };
      // A short browser stall can make two frames due on the same repaint.
      // Give a direct observation a paint of its own before moving on.
      if (frame.detection) break;
    }
    if (latest) this.present(latest.frame, latest.result);
    if (this.video.ended && !this.queue.length) {
      this.finish();
      return;
    }
    this.animation = requestAnimationFrame(this.paint);
  };
}
