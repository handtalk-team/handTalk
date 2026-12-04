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

const BROW_RAISE_ON = 0.18;    // 기준선보다 이만큼 높으면 눈썹 올림
const BROW_FURROW_ON = 0.16;
const NOD_DEG = 7;             // 1.5초 안에 위아래로 이만큼 오가면 끄덕임
const SHAKE_DEG = 9;
const TILT_DEG = 12;
const WINDOW_MS = 1500;

// 모델은 워커 하나에서 한 번만 불러와 화면끼리 같이 쓴다.
// 같은 페이지에서 돌리면 MediaPipe Hands 와 전역 WASM 모듈이 충돌해 손 인식이 멈춘다.
let worker = null;
let ready = null;
const listeners = new Set();

function startWorker() {
  if (!ready) {
    ready = new Promise((resolve) => {
      try {
        worker = new Worker(new URL('./face-worker.js', import.meta.url));
      } catch (e) {
        console.warn('[face] 표정 인식 워커를 만들 수 없어요', e);
        resolve(false);
        return;
      }
      worker.onmessage = (e) => {
        const m = e.data;
        if (m.type === 'ready') resolve(true);
        else if (m.type === 'error') { console.warn('[face] 표정 인식을 쓸 수 없어요', m.message); resolve(false); }
        else if (m.type === 'result') listeners.forEach((fn) => fn(m));
      };
      worker.onerror = (e) => { console.warn('[face] 워커 오류', e.message); resolve(false); };
      worker.postMessage({ type: 'init' });
    });
  }
  return ready;
}

export class FaceTracker {
  #ok = false; #busy = false; #lastTs = 0; #hist = [];
  #base = null;               // 평소 표정·자세 기준선
  #onResult = (m) => this.#update(m);
  state = null;               // 마지막 결과

  /** 처음 한 번 모델을 불러온다 (손 인식과 별개 워커). 실패하면 false — 표정 없이 손 인식만 계속 */
  async load() {
    this.#ok = await startWorker();
    if (this.#ok) listeners.add(this.#onResult);
    return this.#ok;
  }

  /** 영상 한 장을 워커로 보낸다 (초당 약 10번, 앞 결과가 오기 전엔 건너뜀). 마지막 state 를 돌려준다 */
  detect(video, nowMs = performance.now()) {
    if (!this.#ok || this.#busy || nowMs - this.#lastTs < 90 || !video.videoWidth) return this.state;
    this.#lastTs = nowMs;
    this.#busy = true;
    createImageBitmap(video).then((bitmap) => {
      worker.postMessage({ type: 'frame', bitmap, ts: nowMs }, [bitmap]);
    }).catch(() => { this.#busy = false; });
    return this.state;
  }

  close() { listeners.delete(this.#onResult); this.#ok = false; }

  #update(m) {
    this.#busy = false;
    const nowMs = m.ts;
    if (!m.face) { this.state = null; this.#hist = []; return; }
    const s = m.face.scores;
    const mat = m.face.mat;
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
