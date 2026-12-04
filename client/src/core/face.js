/**
 * FaceTracker — 수어의 비수지 신호(표정·머리 움직임)를 웹캠에서 읽는다.
 * MediaPipe Face Landmarker(tasks-vision)의 표정 계수(blendshape)와 머리 회전 행렬을 쓴다.
 *
 *   눈썹 올림  → 예/아니오 질문     눈썹 찡그림 → 의문사 질문(누구·무엇·어디…)
 *   고개 젓기  → 부정               고개 끄덕임 → 긍정·맞장구          고개 기울임
 *
 * 사람마다 평소 표정이 달라서, 가만히 있을 때 값을 천천히 따라가는 기준선을 빼고 판단한다.
 * 손 인식보다 덜 자주(초당 약 10번) 돌려 내장 그래픽 부담을 줄인다.
 */

const BASE = 'vendor/mediapipe/tasks';
const MODEL = `${BASE}/face_landmarker.task`;

const BROW_RAISE_ON = 0.18;    // 기준선보다 이만큼 높으면 눈썹 올림
const BROW_FURROW_ON = 0.16;
const NOD_DEG = 7;             // 1.5초 안에 위아래로 이만큼 오가면 끄덕임
const SHAKE_DEG = 9;
const TILT_DEG = 12;
const WINDOW_MS = 1500;

let shared = null;   // 모델은 한 번만 불러와 화면끼리 같이 쓴다

export class FaceTracker {
  #lm = null; #lastTs = 0; #hist = [];
  #base = null;               // 평소 표정·자세 기준선
  state = null;               // 마지막 결과

  /** 처음 한 번 모델을 불러온다. 실패하면 null (표정 없이 손 인식만 계속) */
  load() {
    if (!shared) {
      shared = (async () => {
        try {
          const { FilesetResolver, FaceLandmarker } = await import(`../../${BASE}/vision_bundle.mjs`);
          const files = await FilesetResolver.forVisionTasks(`${BASE}/wasm`);
          const opts = (delegate) => ({
            baseOptions: { modelAssetPath: MODEL, delegate },
            runningMode: 'VIDEO', numFaces: 1,
            outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
          });
          try { return await FaceLandmarker.createFromOptions(files, opts('GPU')); }
          catch { return await FaceLandmarker.createFromOptions(files, opts('CPU')); }
        } catch (e) {
          console.warn('[face] 표정 인식을 쓸 수 없어요', e);
          return null;
        }
      })();
    }
    return shared.then((lm) => { this.#lm = lm; return lm; });
  }

  /** 영상 한 장. 너무 자주 부르면 건너뛴다. 새 결과가 있으면 state 를 바꿔 돌려준다 */
  detect(video, nowMs = performance.now()) {
    if (!this.#lm || nowMs - this.#lastTs < 90 || !video.videoWidth) return this.state;
    this.#lastTs = nowMs;
    let res;
    try { res = this.#lm.detectForVideo(video, nowMs); } catch { return this.state; }
    const bs = res.faceBlendshapes?.[0]?.categories;
    const mat = res.facialTransformationMatrixes?.[0]?.data;
    if (!bs || !mat) { this.state = null; this.#hist = []; return null; }
    const s = Object.fromEntries(bs.map((c) => [c.categoryName, c.score]));
    const raw = {
      brow: ((s.browInnerUp || 0) + ((s.browOuterUpLeft || 0) + (s.browOuterUpRight || 0)) / 2) / 2,
      furrow: ((s.browDownLeft || 0) + (s.browDownRight || 0)) / 2,
      ...headAngles(mat),
    };
    this.#hist.push({ t: nowMs, ...raw });
    while (this.#hist.length && nowMs - this.#hist[0].t > WINDOW_MS) this.#hist.shift();

    // 기준선: 처음엔 바로 맞추고, 그다음엔 아주 천천히 따라간다 (표정을 짓는 짧은 순간은 거의 안 바뀜)
    if (!this.#base) this.#base = { ...raw };
    else for (const k of Object.keys(raw)) this.#base[k] += (raw[k] - this.#base[k]) * 0.01;

    const range = (k) => {
      const v = this.#hist.map((h) => h[k]);
      return Math.max(...v) - Math.min(...v);
    };
    const swings = (k) => {   // 방향이 바뀐 횟수 (작은 떨림은 무시)
      let n = 0, dir = 0, ref = this.#hist[0]?.[k] ?? 0;
      for (const h of this.#hist) {
        const d = h[k] - ref;
        if (Math.abs(d) < 2) continue;
        const nd = Math.sign(d);
        if (dir && nd !== dir) n += 1;
        dir = nd; ref = h[k];
      }
      return n;
    };
    const browRaise = raw.brow - this.#base.brow;
    const browFurrow = raw.furrow - this.#base.furrow;
    const nod = range('pitch') > NOD_DEG && swings('pitch') >= 2 && range('pitch') > range('yaw');
    const shake = range('yaw') > SHAKE_DEG && swings('yaw') >= 2 && range('yaw') > range('pitch');
    const tilt = Math.abs(raw.roll - this.#base.roll) > TILT_DEG;
    const st = {
      brow_raise: round(browRaise), brow_furrow: round(browFurrow),
      pitch: round(raw.pitch - this.#base.pitch), yaw: round(raw.yaw - this.#base.yaw), roll: round(raw.roll - this.#base.roll),
      raised: browRaise > BROW_RAISE_ON, furrowed: browFurrow > BROW_FURROW_ON,
      nod, shake, tilt,
    };
    st.label = faceLabel(st);
    this.state = st;
    return st;
  }

}

/** 화면에 보여 줄 한국어 이름 (가장 뚜렷한 것 하나) */
export function faceLabel(st) {
  if (!st) return '';
  if (st.shake) return '고개 젓기 (부정)';
  if (st.nod) return '고개 끄덕임';
  if (st.furrowed) return '눈썹 찡그림 (의문사 질문)';
  if (st.raised) return '눈썹 올림 (예/아니오 질문)';
  if (st.tilt) return '고개 기울임';
  return '';
}

function round(v) { return Math.round(v * 1000) / 1000; }

/** 4×4 변환 행렬(열 우선) → 머리 회전 각도(도). pitch 위아래, yaw 좌우, roll 기울임 */
function headAngles(m) {
  const r00 = m[0], r10 = m[1], r20 = m[2], r21 = m[6], r22 = m[10];
  const deg = 180 / Math.PI;
  return {
    pitch: Math.atan2(r21, r22) * deg,
    yaw: Math.atan2(-r20, Math.hypot(r00, r10)) * deg,
    roll: Math.atan2(r10, r00) * deg,
  };
}
