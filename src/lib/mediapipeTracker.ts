import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import { convertFileSrc } from "@tauri-apps/api/core";

const WASM_CDN =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";
const MODEL_CDN =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

let landmarkerInstance: FaceLandmarker | null = null;
let loadedPath: string | null = null;

export async function getFaceLandmarker(localModelPath?: string | null): Promise<FaceLandmarker> {
  const target = localModelPath || MODEL_CDN;
  if (landmarkerInstance && loadedPath === target) {
    return landmarkerInstance;
  }
  if (landmarkerInstance) {
    landmarkerInstance.close();
    landmarkerInstance = null;
  }

  const vision = await FilesetResolver.forVisionTasks(WASM_CDN);
  const modelAssetPath = localModelPath ? convertFileSrc(localModelPath) : MODEL_CDN;

  try {
    landmarkerInstance = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath,
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numFaces: 1,
      minFaceDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  } catch {
    // Fallback to CPU delegate if WebGL GPU delegate fails in WebView2.
    landmarkerInstance = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath,
        delegate: "CPU",
      },
      runningMode: "VIDEO",
      numFaces: 1,
      minFaceDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  }
  loadedPath = target;
  return landmarkerInstance;
}
