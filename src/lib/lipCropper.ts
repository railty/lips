/**
 * Exact TypeScript port of Engine/flanchors.py + Engine/flcrops.py
 * for Option A (frontend MediaPipe FaceLandmarker + affine 96x96 lip/face crops).
 */

import type { NormalizedLandmark } from "@mediapipe/tasks-vision";

export const CROP_SIZE = 96;
export const REF_CANVAS = 256;

// MediaPipe FaceMesh indices matching Engine/flanchors.py
const RIGHT_EYE = [33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246, 7];
const LEFT_EYE = [263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466, 249];
const NOSE_BASE = [97, 98, 2, 326, 327];
const LIPS = [
  0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191,
  267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415,
];
const MOUTH_CORNERS: [number, number] = [61, 291];
const INNER_LIPS: [number, number] = [13, 14];

// Reference points from convert_flare.py manifest.json
export const LIP_REFERENCE: Point[] = [
  { x: 102.074, y: 94.272 },
  { x: 156.361, y: 93.578 },
  { x: 129.004, y: 135.903 },
  { x: 129.313, y: 157.823 },
];

export interface Point {
  x: number;
  y: number;
}

/** 2D similarity transform: x' = a*x - b*y + tx, y' = b*x + a*y + ty */
interface Similarity2D {
  a: number;
  b: number;
  tx: number;
  ty: number;
}

export interface CropFrameResult {
  /** Concatenated lip (96x96) + face (96x96) grayscale uint8 array (18,432 bytes). */
  packed: Uint8Array;
  lip: Uint8Array;
  face: Uint8Array;
  energy: number;
  anchors: Point[];
}

function meanPoint(landmarks: NormalizedLandmark[], indices: number[], w: number, h: number): Point {
  let sx = 0;
  let sy = 0;
  for (const idx of indices) {
    const p = landmarks[idx];
    sx += p.x * w;
    sy += p.y * h;
  }
  const n = indices.length;
  return { x: sx / n, y: sy / n };
}

export function extractAnchors(
  landmarks: NormalizedLandmark[],
  width: number,
  height: number
): Point[] {
  return [
    meanPoint(landmarks, RIGHT_EYE, width, height),
    meanPoint(landmarks, LEFT_EYE, width, height),
    meanPoint(landmarks, NOSE_BASE, width, height),
    meanPoint(landmarks, LIPS, width, height),
  ];
}

export function mouthOpenEnergy(
  landmarks: NormalizedLandmark[],
  width: number,
  height: number
): number {
  const c0 = landmarks[MOUTH_CORNERS[0]];
  const c1 = landmarks[MOUTH_CORNERS[1]];
  const i0 = landmarks[INNER_LIPS[0]];
  const i1 = landmarks[INNER_LIPS[1]];
  const wDx = (c0.x - c1.x) * width;
  const wDy = (c0.y - c1.y) * height;
  const lipWidth = Math.hypot(wDx, wDy) + 1e-6;
  const hDx = (i0.x - i1.x) * width;
  const hDy = (i0.y - i1.y) * height;
  return Math.hypot(hDx, hDy) / lipWidth;
}

/**
 * Exact 2D similarity least-squares fit (uniform scale + rotation + translation),
 * matching OpenCV's estimateAffinePartial2D for the 4 clean face anchors.
 */
function estimateSimilarity2D(src: Point[], dst: Point[]): Similarity2D {
  const n = src.length;
  let sMeanX = 0,
    sMeanY = 0,
    dMeanX = 0,
    dMeanY = 0;
  for (let i = 0; i < n; i++) {
    sMeanX += src[i].x;
    sMeanY += src[i].y;
    dMeanX += dst[i].x;
    dMeanY += dst[i].y;
  }
  sMeanX /= n;
  sMeanY /= n;
  dMeanX /= n;
  dMeanY /= n;

  let denom = 0;
  let numA = 0;
  let numB = 0;
  for (let i = 0; i < n; i++) {
    const sx = src[i].x - sMeanX;
    const sy = src[i].y - sMeanY;
    const dx = dst[i].x - dMeanX;
    const dy = dst[i].y - dMeanY;
    denom += sx * sx + sy * sy;
    numA += sx * dx + sy * dy;
    numB += sx * dy - sy * dx;
  }

  if (denom < 1e-6) {
    return { a: 1, b: 0, tx: dMeanX - sMeanX, ty: dMeanY - sMeanY };
  }
  const a = numA / denom;
  const b = numB / denom;
  const tx = dMeanX - (a * sMeanX - b * sMeanY);
  const ty = dMeanY - (b * sMeanX + a * sMeanY);
  return { a, b, tx, ty };
}

function rgbaToGray(rgba: Uint8ClampedArray, out: Uint8Array): void {
  const pixels = out.length;
  for (let i = 0; i < pixels; i++) {
    const o = i * 4;
    // Matches OpenCV BGR2GRAY / Rec.601 luminance weights
    out[i] = Math.round(0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2]);
  }
}

export class LipCropper {
  private readonly history: Point[][] = [];
  private readonly maxWindow = 6; // Live causal half-window equivalent of smoothing_window=12
  private readonly warpCanvas: HTMLCanvasElement;
  private readonly warpCtx: CanvasRenderingContext2D;
  private readonly faceCanvas: HTMLCanvasElement;
  private readonly faceCtx: CanvasRenderingContext2D;
  private readonly lipCanvas: HTMLCanvasElement;
  private readonly lipCtx: CanvasRenderingContext2D;
  private prevOpen = 0;

  constructor() {
    this.warpCanvas = document.createElement("canvas");
    this.warpCanvas.width = REF_CANVAS;
    this.warpCanvas.height = REF_CANVAS;
    this.warpCtx = this.warpCanvas.getContext("2d", { willReadFrequently: true })!;

    this.faceCanvas = document.createElement("canvas");
    this.faceCanvas.width = CROP_SIZE;
    this.faceCanvas.height = CROP_SIZE;
    this.faceCtx = this.faceCanvas.getContext("2d", { willReadFrequently: true })!;

    this.lipCanvas = document.createElement("canvas");
    this.lipCanvas.width = CROP_SIZE;
    this.lipCanvas.height = CROP_SIZE;
    this.lipCtx = this.lipCanvas.getContext("2d", { willReadFrequently: true })!;
  }

  reset(): void {
    this.history.length = 0;
    this.prevOpen = 0;
  }

  private smooth(current: Point[]): Point[] {
    this.history.push(current);
    if (this.history.length > this.maxWindow) {
      this.history.shift();
    }
    const m = this.history.length;
    const avg: Point[] = [
      { x: 0, y: 0 },
      { x: 0, y: 0 },
      { x: 0, y: 0 },
      { x: 0, y: 0 },
    ];
    for (const h of this.history) {
      for (let i = 0; i < 4; i++) {
        avg[i].x += h[i].x / m;
        avg[i].y += h[i].y / m;
      }
    }
    // Re-center to current frame centroid just like flcrops._smoothed
    let curCx = 0,
      curCy = 0,
      avgCx = 0,
      avgCy = 0;
    for (let i = 0; i < 4; i++) {
      curCx += current[i].x / 4;
      curCy += current[i].y / 4;
      avgCx += avg[i].x / 4;
      avgCy += avg[i].y / 4;
    }
    const dx = curCx - avgCx;
    const dy = curCy - avgCy;
    return avg.map((p) => ({ x: p.x + dx, y: p.y + dy }));
  }

  process(
    source: HTMLVideoElement,
    landmarks: NormalizedLandmark[]
  ): CropFrameResult | null {
    const vw = source.videoWidth;
    const vh = source.videoHeight;
    if (!vw || !vh) return null;

    const rawAnchors = extractAnchors(landmarks, vw, vh);
    const smoothed = this.smooth(rawAnchors);
    const tf = estimateSimilarity2D(smoothed, LIP_REFERENCE);

    // Draw warped 256x256 reference frame
    this.warpCtx.fillStyle = "#000000";
    this.warpCtx.fillRect(0, 0, REF_CANVAS, REF_CANVAS);
    this.warpCtx.save();
    this.warpCtx.setTransform(tf.a, tf.b, -tf.b, tf.a, tf.tx, tf.ty);
    this.warpCtx.drawImage(source, 0, 0, vw, vh);
    this.warpCtx.restore();

    // 1. Lip crop: 96x96 centered on transformed mouth anchor
    const half = CROP_SIZE / 2;
    const mouthX = tf.a * smoothed[3].x - tf.b * smoothed[3].y + tf.tx;
    const mouthY = tf.b * smoothed[3].x + tf.a * smoothed[3].y + tf.ty;
    const cx = Math.round(Math.min(REF_CANVAS - half, Math.max(half, mouthX)));
    const cy = Math.round(Math.min(REF_CANVAS - half, Math.max(half, mouthY)));

    this.lipCtx.drawImage(
      this.warpCanvas,
      cx - half,
      cy - half,
      CROP_SIZE,
      CROP_SIZE,
      0,
      0,
      CROP_SIZE,
      CROP_SIZE
    );
    const lipRgba = this.lipCtx.getImageData(0, 0, CROP_SIZE, CROP_SIZE).data;
    const lip = new Uint8Array(CROP_SIZE * CROP_SIZE);
    rgbaToGray(lipRgba, lip);

    // 2. Face crop: 256x256 warped frame downsampled to 96x96
    this.faceCtx.drawImage(
      this.warpCanvas,
      0,
      0,
      REF_CANVAS,
      REF_CANVAS,
      0,
      0,
      CROP_SIZE,
      CROP_SIZE
    );
    const faceRgba = this.faceCtx.getImageData(0, 0, CROP_SIZE, CROP_SIZE).data;
    const face = new Uint8Array(CROP_SIZE * CROP_SIZE);
    rgbaToGray(faceRgba, face);

    const packed = new Uint8Array(CROP_SIZE * CROP_SIZE * 2);
    packed.set(lip, 0);
    packed.set(face, CROP_SIZE * CROP_SIZE);

    const open = mouthOpenEnergy(landmarks, vw, vh);
    const energy = Math.abs(open - this.prevOpen) * 4.0 + open * 0.25;
    this.prevOpen = open;

    return { packed, lip, face, energy, anchors: smoothed };
  }
}

export function renderGrayToCanvas(gray: Uint8Array, canvas: HTMLCanvasElement): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  if (canvas.width !== CROP_SIZE || canvas.height !== CROP_SIZE) {
    canvas.width = CROP_SIZE;
    canvas.height = CROP_SIZE;
  }
  const img = ctx.createImageData(CROP_SIZE, CROP_SIZE);
  const d = img.data;
  for (let i = 0; i < gray.length; i++) {
    const v = gray[i];
    const o = i * 4;
    d[o] = v;
    d[o + 1] = v;
    d[o + 2] = v;
    d[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}
