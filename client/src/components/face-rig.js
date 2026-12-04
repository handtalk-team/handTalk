/**
 * 메타휴먼 얼굴 표정 — 블렌드셰이프 없이 얼굴 뼈(FACIAL_*)를 직접 움직인다.
 *
 * 메타휴먼 얼굴은 모프 타깃이 아니라 뼈 800여 개로 움직이는 구조라서(언리얼에서는 RigLogic 이 계산),
 * 브라우저에서는 표정 단위(AU, 얼굴 근육 움직임 단위)마다 관련 뼈를 얼마나 옮기고 돌릴지 정해 두고 섞는다.
 * 입 모양은 다루지 않는다 (입 모양 수어 표현은 따로 정하기로 해서 제외).
 *
 *   browInnerUp  눈썹 안쪽 올림 (AU1: 슬픔, 걱정, 놀람)
 *   browOuterUp  눈썹 바깥 올림 (AU2: 놀람, 예/아니오 질문)
 *   browDown     눈썹 내리며 모음 (AU4: 화남, 의문사 질문, 집중)
 *   eyeWide      눈 크게 뜸 (AU5)
 *   squint       아래 눈꺼풀 올림·눈 가늘게 (AU7)
 *   cheekRaise   볼 올림 (AU6: 웃는 눈)
 *   noseWrinkle  콧등 찡그림 (AU9: 싫음)
 *   blink        눈 감음 (깜박임, 피곤함)
 *
 * 값은 0~1, 좌우는 같이 움직인다. 위치는 cm, 회전은 도(°), 축은 쉬는 자세의 머리 기준
 * (x: 아바타 왼쪽, y: 위, z: 앞).
 */

const L = 'FACIAL_L_', R = 'FACIAL_R_';
const BROW_IN = ['ForeheadIn', 'ForeheadInA', 'ForeheadInB', 'ForeheadInSkin'];
const BROW_MID = ['ForeheadMid', 'ForeheadMidSkin'];
const BROW_OUT = ['ForeheadOut', 'ForeheadOutA', 'ForeheadOutB', 'ForeheadOutSkin'];

// [뼈(좌우 공통 이름), 이동 [x(안쪽 −/바깥 +), y, z], 회전(도, 머리 x축 기준: + 가 아래로 감김)]
export const AU = {
  browInnerUp: [
    ...BROW_IN.map((b) => [b, [-0.04, 0.95, 0.08]]),
    ...BROW_MID.map((b) => [b, [0, 0.4, 0.02]]),
  ],
  browOuterUp: [
    ...BROW_OUT.map((b) => [b, [0, 0.85, 0.05]]),
    ...BROW_MID.map((b) => [b, [0, 0.5, 0.03]]),
  ],
  browDown: [
    ...BROW_IN.map((b) => [b, [-0.38, -0.6, 0.18]]),
    ...BROW_MID.map((b) => [b, [-0.18, -0.45, 0.08]]),
    ...BROW_OUT.map((b) => [b, [0, -0.22, 0]]),
    ['EyelidUpperFurrow', [0, -0.18, 0]],
  ],
  eyeWide: [
    ['EyelidUpperA', null, -11], ['EyelidUpperB', null, -11], ['EyelashesUpperA', null, -11],
    ['EyelidUpperFurrow', [0, 0.12, 0]],
  ],
  squint: [
    ['EyelidLowerA', null, -12], ['EyelidLowerB', null, -12],
    ['EyelidUpperA', null, 6], ['EyelidUpperB', null, 6], ['EyelashesUpperA', null, 6],
    ['EyesackLower', [0, 0.18, 0.04]],
  ],
  cheekRaise: [
    ['CheekInner', [0, 0.45, 0.1]], ['CheekOuter', [0.08, 0.5, 0.06]], ['CheekLower', [0, 0.3, 0.06]],
    ['EyesackLower', [0, 0.25, 0.06]],
    ['EyelidLowerA', null, -8], ['EyelidLowerB', null, -8],
  ],
  noseWrinkle: [
    ['Nostril', [0, 0.28, 0]], ['NoseUpper', [0, 0.2, 0.03]], ['NasolabialBulge', [0, 0.26, 0.08]],
    ...BROW_IN.map((b) => [b, [-0.12, -0.18, 0.05]]),
  ],
  blink: [
    ['EyelidUpperA', null, 32], ['EyelidUpperB', null, 32], ['EyelashesUpperA', null, 32],
    ['EyelidLowerA', null, -6], ['EyelidLowerB', null, -6],
  ],
};
export const AU_NAMES = Object.keys(AU);

export class FaceRig {
  #entries = [];   // 뼈마다 { node, restPos, restQ, terms: [{au, dpos(로컬), axis(로컬), deg}] }
  #weights = Object.fromEntries(AU_NAMES.map((k) => [k, 0]));

  /** face: 얼굴 gltf scene, head: 얼굴 뼈대의 head 노드 */
  constructor(face, head) {
    const THREE = window.THREE;
    const byName = new Map();
    face.traverse((o) => { const n = o.userData?.boneName || o.name; if (n?.startsWith('FACIAL_')) byName.set(n, o); });
    face.updateMatrixWorld(true);
    // 머리 기준 축은 뼈 로컬 축(언리얼 본 축이라 제각각)이 아니라 얼굴 자체로 정한다:
    // x = 오른눈→왼눈, y = 턱→이마 (x 에 수직), z = 앞 (코끝 쪽)
    const P = (n) => byName.get(n)?.getWorldPosition(new THREE.Vector3());
    const le = P(`${L}Eye`), re = P(`${R}Eye`), fh = P('FACIAL_C_Forehead'), ch = P('FACIAL_C_Chin'), nt = P('FACIAL_C_NoseTip');
    if (!le || !re || !fh || !ch) throw new Error('얼굴 기준 뼈 없음');
    const axes = { x: le.clone().sub(re).normalize() };
    const up = fh.clone().sub(ch);
    axes.y = up.sub(axes.x.clone().multiplyScalar(up.dot(axes.x))).normalize();
    axes.z = new THREE.Vector3().crossVectors(axes.x, axes.y).normalize();
    if (nt && axes.z.dot(nt.clone().sub(le)) < 0) axes.z.negate();
    this.axes = axes;

    const map = new Map();
    for (const [au, terms] of Object.entries(AU)) {
      for (const [bone, t, deg] of terms) {
        for (const [pre, sx] of [[L, 1], [R, -1]]) {
          const node = byName.get(pre + bone);
          if (!node) continue;
          // 같은 표정에서 부모 뼈도 움직이면 자식은 따라가므로 두 번 옮기지 않는다
          let e = map.get(node);
          if (!e) {
            e = { node, restPos: node.position.clone(), restQ: node.quaternion.clone(), terms: [] };
            map.set(node, e);
          }
          const parentQ = node.parent.getWorldQuaternion(new THREE.Quaternion()).invert();
          const parentS = node.parent.getWorldScale(new THREE.Vector3()).x || 1;
          const term = { au };
          if (t) {
            const w = new THREE.Vector3()
              .addScaledVector(axes.x, t[0] * sx)   // x: 바깥쪽 + (왼쪽 얼굴은 +x, 오른쪽은 −x)
              .addScaledVector(axes.y, t[1])
              .addScaledVector(axes.z, t[2])
              .multiplyScalar(0.01 / parentS);       // cm → 부모 로컬 단위
            term.dpos = w.applyQuaternion(parentQ);
          }
          if (deg) {
            // 머리 좌우축 기준 회전을 이 뼈 로컬 축으로: 로컬 = (부모·자신의 쉬는 월드 회전)^-1 · 월드축
            const nodeQ = node.getWorldQuaternion(new THREE.Quaternion()).invert();
            term.axis = axes.x.clone().applyQuaternion(nodeQ).normalize();
            term.deg = deg;
          }
          e.terms.push(term);
        }
      }
    }
    // 부모·자식이 같은 표정 단위에 같이 들어 있으면 자식 쪽은 뺀다
    for (const e of map.values()) {
      for (let p = e.node.parent; p; p = p.parent) {
        const pe = map.get(p);
        if (!pe) continue;
        const aus = new Set(pe.terms.filter((t) => t.dpos).map((t) => t.au));
        e.terms = e.terms.filter((t) => !(t.dpos && aus.has(t.au)));
      }
    }
    this.#entries = [...map.values()];
    this.bones = this.#entries.length;
    this._q = new THREE.Quaternion();
  }

  set(weights) {
    for (const k of AU_NAMES) this.#weights[k] = Math.max(0, Math.min(1, weights[k] || 0));
  }

  /** 지금 가중치로 뼈를 옮긴다. 동작(#applyPose)이 뼈 회전을 덮어쓴 다음에 부른다. */
  apply() {
    const w = this.#weights;
    const q = this._q;
    for (const e of this.#entries) {
      e.node.position.copy(e.restPos);
      e.node.quaternion.copy(e.restQ);
      let deg = 0, axis = null;
      for (const t of e.terms) {
        const k = w[t.au];
        if (!k) continue;
        if (t.dpos) e.node.position.addScaledVector(t.dpos, k);
        if (t.deg) { deg += t.deg * k; axis = t.axis; }
      }
      if (axis && deg) e.node.quaternion.multiply(q.setFromAxisAngle(axis, deg * Math.PI / 180));
    }
    this.#deformBrows();
  }

  /**
   * 눈썹은 얼굴 뼈에 스킨되지 않은 따로 된 메시(카드)라서, 정점마다 가까운 이마 뼈 몇 개를 정해 두고
   * 그 뼈들이 머리 기준으로 움직인 만큼 같이 옮긴다 (얼굴 피부와 눈썹이 따로 놀지 않게).
   * brows: 머리 뼈에 붙어 있는 눈썹 장면, head: 같은 머리 뼈
   */
  bindBrows(brows, head) {
    const THREE = window.THREE;
    const anchors = this.#entries.filter((e) => /Forehead|EyelidUpperFurrow/.test(e.node.userData?.boneName || e.node.name || ''));
    if (!anchors.length) return;
    brows.updateMatrixWorld(true);
    const headInv = head.matrixWorld.clone().invert();
    const restA = anchors.map((e) => e.node.getWorldPosition(new THREE.Vector3()));
    const restH = restA.map((v) => v.clone().applyMatrix4(headInv));
    const meshes = [];
    const v = new THREE.Vector3();
    brows.traverse((o) => {
      if (!o.isMesh) return;
      const pos = o.geometry.attributes.position;
      const toHeadLin = new THREE.Matrix3().setFromMatrix4(headInv.clone().multiply(o.matrixWorld));
      const fromHeadLin = toHeadLin.clone().invert();
      const K = 3, n = pos.count;
      const idx = new Uint16Array(n * K), wts = new Float32Array(n * K);
      for (let i = 0; i < n; i++) {
        v.fromBufferAttribute(pos, i).applyMatrix4(o.matrixWorld);
        const d = restA.map((a, j) => [a.distanceToSquared(v), j]).sort((a, b) => a[0] - b[0]).slice(0, K);
        let sum = 0;
        d.forEach(([dd], k) => { wts[i * K + k] = 1 / (dd + 1e-10); sum += wts[i * K + k]; });
        d.forEach(([, j], k) => { idx[i * K + k] = j; wts[i * K + k] /= sum; });
      }
      meshes.push({ pos, rest: pos.array.slice(), idx, wts, K, fromHeadLin });
    });
    this.#brows = { anchors, restH, head, meshes, delta: anchors.map(() => new THREE.Vector3()), moved: false };
  }

  #brows = null;
  #deformBrows() {
    const b = this.#brows;
    if (!b) return;
    const THREE = window.THREE;
    b.head.updateWorldMatrix(true, false);
    const headInv = this._m || (this._m = new THREE.Matrix4());
    headInv.copy(b.head.matrixWorld).invert();
    let any = false;
    b.anchors.forEach((e, j) => {
      e.node.updateWorldMatrix(true, false);
      const d = b.delta[j].setFromMatrixPosition(e.node.matrixWorld).applyMatrix4(headInv).sub(b.restH[j]);
      if (d.lengthSq() > 1e-14) any = true;
    });
    if (!any && !b.moved) return;
    b.moved = any;
    const t = this._v || (this._v = new THREE.Vector3());
    for (const m of b.meshes) {
      const a = m.pos.array, r = m.rest, K = m.K;
      for (let i = 0, n = m.pos.count; i < n; i++) {
        t.set(0, 0, 0);
        for (let k = 0; k < K; k++) t.addScaledVector(b.delta[m.idx[i * K + k]], m.wts[i * K + k]);
        t.applyMatrix3(m.fromHeadLin);
        a[i * 3] = r[i * 3] + t.x; a[i * 3 + 1] = r[i * 3 + 1] + t.y; a[i * 3 + 2] = r[i * 3 + 2] + t.z;
      }
      m.pos.needsUpdate = true;
    }
  }
}

/**
 * 표정 이름 → 표정 단위 가중치. 서버(비수지 신호)가 보내는 kind 와 같은 이름.
 * 문법 표정(질문·부정)과 감정 표정. 입은 움직이지 않는다.
 */
export const EXPRESSIONS = {
  yn:        { browInnerUp: 0.8, browOuterUp: 1.0, eyeWide: 0.6 },            // 예/아니오 질문: 눈썹 올리고 눈 크게
  wh:        { browDown: 0.9, squint: 0.5 },                                  // 의문사 질문: 눈썹 모아 내리고 눈 가늘게
  neg:       { browDown: 0.45, squint: 0.25, noseWrinkle: 0.2 },              // 부정: 찡그림 + 고개 젓기
  happy:     { cheekRaise: 0.9, squint: 0.35, browOuterUp: 0.2 },
  sad:       { browInnerUp: 1.0, browDown: 0.25, blink: 0.25 },
  angry:     { browDown: 1.0, squint: 0.6, noseWrinkle: 0.35 },
  fear:      { browInnerUp: 1.0, browOuterUp: 0.7, eyeWide: 1.0 },
  disgust:   { noseWrinkle: 0.9, browDown: 0.5, squint: 0.5 },
  tired:     { blink: 0.55, browInnerUp: 0.35 },
  pain:      { browDown: 0.7, browInnerUp: 0.5, squint: 0.8 },
  surprise:  { browInnerUp: 0.9, browOuterUp: 1.0, eyeWide: 1.0 },
  sorry:     { browInnerUp: 0.75, blink: 0.18 },
  emphasis:  { browDown: 0.35, squint: 0.3 },
};
