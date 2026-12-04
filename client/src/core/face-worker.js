/**
 * 표정 인식 워커 — MediaPipe Face Landmarker 를 손 인식(MediaPipe Hands)과 다른 실행 공간에서 돌린다.
 * 두 라이브러리가 같은 페이지에서는 전역 WASM 모듈(Module)을 두고 충돌해 손 인식이 멈추기 때문.
 * 메인 화면이 영상 한 장(ImageBitmap)을 보내면 표정 계수와 머리 회전 행렬만 돌려준다.
 *
 * 일반(classic) 워커여야 한다: tasks-vision 이 WASM 로더를 importScripts 로 읽는데, 모듈 워커에는 그게 없다.
 * 그래서 라이브러리는 CommonJS 판(vision_bundle.cjs)을 읽어 직접 실행한다.
 */
const BASE = new URL('../../vendor/mediapipe/tasks/', self.location.href).href;
let lm = null;

async function loadLib() {
  const code = await (await fetch(`${BASE}vision_bundle.cjs`)).text();
  const module = { exports: {} };
  new Function('module', 'exports', code)(module, module.exports);
  return module.exports;
}

async function init() {
  const { FilesetResolver, FaceLandmarker } = await loadLib();
  const files = await FilesetResolver.forVisionTasks(`${BASE}wasm`);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: `${BASE}face_landmarker.task`, delegate },
    runningMode: 'VIDEO', numFaces: 1,
    outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
  });
  try { lm = await FaceLandmarker.createFromOptions(files, opts('GPU')); }
  catch { lm = await FaceLandmarker.createFromOptions(files, opts('CPU')); }
}

self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'init') {
    try { await init(); self.postMessage({ type: 'ready' }); }
    catch (err) { self.postMessage({ type: 'error', message: String(err) }); }
    return;
  }
  if (m.type === 'frame') {
    let out = { type: 'result', ts: m.ts, face: null };
    try {
      if (lm) {
        const r = lm.detectForVideo(m.bitmap, m.ts);
        const bs = r.faceBlendshapes?.[0]?.categories;
        const mat = r.facialTransformationMatrixes?.[0]?.data;
        if (bs && mat) out.face = { scores: Object.fromEntries(bs.map((c) => [c.categoryName, c.score])), mat: Array.from(mat) };
      }
    } catch (err) {
      out = { type: 'result', ts: m.ts, face: null, error: String(err) };
    } finally {
      m.bitmap.close?.();
    }
    self.postMessage(out);
  }
};
