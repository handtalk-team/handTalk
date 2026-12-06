/** 개발자 도구 — 인식 모델용 수어 샘플 녹화 (기존 데이터 수집 기능) */
import { h, toast } from '../core/dom.js';
import { on, state } from '../core/store.js';
import { CameraCapture } from '../core/camera.js';
import * as session from '../core/session.js';

export function render(root) {
  const video = h('video', { autoplay: true, muted: true, playsinline: true });
  const canvas = h('canvas');
  const label = h('input.input#label', { placeholder: '레이블 (예: 아프다)' });
  const counts = h('div.list');
  const bar = h('i', { style: { width: '0%' } });
  const camera = new CameraCapture(video, canvas);
  const tally = {};
  let busy = false;

  const record = () => {
    const l = label.value.trim();
    if (!l) return toast('레이블을 입력하세요.', 'warning');
    if (!session.isServerOnline()) return toast('서버에 연결되지 않았습니다.', 'error');
    if (busy) return;
    if (!state.session?.active) session.startSession({ mode: 'word', scenario: 'hospital', title: '데이터 수집' });
    busy = true;
    bar.style.transition = 'none'; bar.style.width = '0%';
    requestAnimationFrame(() => requestAnimationFrame(() => { bar.style.transition = 'width 2s linear'; bar.style.width = '100%'; }));
    session.collectSample(l);
    setTimeout(() => { busy = false; bar.style.width = '0%'; }, 2100);
  };

  const offs = [
    on('collect', (m) => {
      tally[m.label] = m.count;
      counts.replaceChildren(...Object.entries(tally).map(([k, v]) => h('div.list-row', h('div.grow.t', k), h('span.num', `${v}개`))));
    }),
  ];
  // 내 손 등록: 단어마다 정해진 횟수를 화면이 세어 주며 자동으로 녹화한다 (맞춤 인식기용, server personal.py)
  const words = h('input.input', { value: '감사 죄송 괜찮다 좋다 싫다' });
  const reps = h('input.input', { type: 'number', min: 1, max: 20, value: 6, style: { width: '80px' } });
  const cue = h('div', { style: { fontSize: 'var(--fs-xl)', fontWeight: 700, minHeight: '1.5em', textAlign: 'center' } });
  const how = h('div', { style: { fontSize: 'var(--fs-l)', textAlign: 'center', minHeight: '1.5em', color: 'var(--fg-2)' } });
  const describe = async (w) => {
    try { return (await (await fetch(`/api/v1/curriculum/describe?word=${encodeURIComponent(w)}`)).json()).description || ''; }
    catch { return ''; }
  };
  const guidedBtn = h('button.btn.btn-primary', { onclick: () => guided() }, '내 손 등록 시작');
  let stop = false;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  async function guided() {
    const list = words.value.split(/[\s,]+/).filter(Boolean);
    const n = Math.max(1, Math.min(20, Number(reps.value) || 6));
    if (!list.length) return toast('단어를 적어 주세요.', 'warning');
    if (!session.isServerOnline()) return toast('서버에 연결되지 않았습니다.', 'error');
    if (!state.session?.active) session.startSession({ mode: 'word', scenario: 'hospital', title: '데이터 수집' });
    guidedBtn.disabled = true; stop = false;
    try {
      for (const w of list) {
        // 단어가 바뀔 때마다 동작 설명을 먼저 보여 주고 읽을 시간을 준다
        how.textContent = (await describe(w)) || '단어 연습에서 선생님 시범을 보고 같은 동작을 해 주세요.';
        for (let c = 6; c > 0 && !stop; c--) { cue.textContent = `다음 단어: ${w} · 설명을 읽어 보세요 ${c}`; await sleep(1000); }
        for (let i = 1; i <= n && !stop; i++) {
          for (let c = 3; c > 0; c--) { cue.textContent = `${w} (${i}/${n}) · 손 내리고 준비 ${c}`; await sleep(800); }
          cue.textContent = `${w} — 지금 하세요!`;
          label.value = w;
          record();
          await sleep(2300);
        }
      }
      how.textContent = '';
      cue.textContent = stop ? '중단했어요' : '등록 끝! 이제 단어 연습에서 내 동작과 비교해 판정해요.';
    } finally { guidedBtn.disabled = false; }
  }

  const keys = (e) => { if (e.code === 'Space' && document.activeElement !== label) { e.preventDefault(); record(); } };
  document.addEventListener('keydown', keys);

  root.append(h('div.container',
    h('div.section-head', h('div', h('h2', { style: { fontSize: 'var(--fs-xl)' } }, '데이터 수집'),
      h('p', '인식 모델 학습용 샘플을 2초씩 녹화해 서버에 저장해요. 개발용 기능입니다.'))),
    h('div', { style: { display: 'grid', gridTemplateColumns: 'minmax(0, 1.4fr) minmax(0, 1fr)', gap: '16px' } },
      h('div.card', { style: { overflow: 'hidden' } }, h('div.camera-wrap', { style: { aspectRatio: '4 / 3' } }, video, canvas)),
      h('div.card.card-pad', { style: { display: 'flex', flexDirection: 'column', gap: '12px' } },
        h('div.field', h('label', { for: 'label' }, '레이블'), label),
        h('button.btn.btn-primary.btn-lg', { onclick: record }, '녹화 시작 ', h('kbd', 'Space')),
        h('div.progress', bar),
        h('div.eyebrow', '저장된 샘플'), counts)),
    h('div.card.card-pad', { style: { marginTop: '16px', display: 'flex', flexDirection: 'column', gap: '10px' } },
      h('h2', { style: { fontSize: 'var(--fs-l)' } }, '내 손 등록 (맞춤 인식)'),
      h('p.muted', { style: { fontSize: '13px' } }, '단어마다 여러 번 녹화해 두면 단어 연습에서 내 동작과 비교해 더 정확하게 판정해요. 화면이 "지금 하세요!"라고 하면 2초 안에 수어를 한 번 하고 손을 내리세요.'),
      h('div', { style: { display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' } },
        h('label', '단어'), words, h('label', '횟수'), reps, guidedBtn,
        h('button.btn', { onclick: () => { stop = true; } }, '그만')),
      cue, how)));

  session.attachCamera(camera);
  camera.start().catch((e) => toast(`카메라를 켤 수 없어요: ${e.message}`, 'error'));
  return () => {
    offs.forEach((f) => f());
    document.removeEventListener('keydown', keys);
    camera.stop();
    if (state.session?.active) session.endSession({ save: false });
  };
}
