/**
 * 실시간 학습 화면 — 세 모드가 같은 레이아웃을 쓰고 오른쪽 목표 카드와 버튼만 달라진다.
 *   왼쪽: AI 선생님(아바타 + 자막 + 글로스)   가운데: 나(카메라 + 실시간 인식)   오른쪽: 목표, 대화 기록, 조작
 */
import { h, icon, clear, toast } from '../core/dom.js';
import { state, on, loadSettings, saveSettings } from '../core/store.js';
import { courseTitle, modeTitle } from '../core/api.js';
import { CameraCapture } from '../core/camera.js';
import * as session from '../core/session.js';
import { createAvatarStage } from '../components/avatar-stage.js';

// 선생님 거울 모드: 따라 하기 쉽게 기본으로 켠다 (선생님의 왼손이 내 왼손 쪽에 보임). 끄면 설정에 false 로 남는다
const mirrorOn = () => loadSettings().mirrorTutor !== false;

export function render(root, { mode = 'word', id = '' }) {
  const title = courseTitle(mode, id);
  const offs = [];
  let camera = null;
  let avatar = null;
  let faceTimer = 0;
  let camOff = null;

  root.classList.add('fill');
  showGate();

  return () => {
    offs.forEach((f) => f());
    if (state.session?.active) session.endSession();
    camera?.stop();
    avatar?.destroy();
  };

  // ── 시작 전 점검 ─────────────────────────────────────────────
  function showGate() {
    offs.splice(0).forEach((f) => f());
    camera?.stop();
    avatar?.destroy();
    avatar = null;
    clear(root);
    const items = {
      server: h('div.check', h('span.s', icon('server', 12)), '학습 서버 연결'),
      camera: h('div.check', h('span.s', icon('camera', 12)), '카메라 사용 권한 (시작할 때 요청해요)'),
      avatar: h('div.check', h('span.s', icon('check', 12)), 'AI 선생님 준비'),
    };
    const startBtn = h('button.btn.btn-primary.btn-lg', { onclick: start }, icon('play'), '수업 시작');
    const refresh = () => {
      const ok = session.isServerOnline();
      items.server.toggleAttribute('data-ok', ok);
      items.avatar.toggleAttribute('data-ok', typeof THREE !== 'undefined');
      startBtn.disabled = !ok;
      startBtn.lastChild.textContent = ok ? '수업 시작' : '서버 연결을 기다리는 중';
    };
    offs.push(on('connection', refresh));
    root.append(h('div.session-gate', h('div.card.gate-card',
      h('div', h('span.chip.chip-brand', modeTitle(mode)), ' '),
      h('h2', title),
      h('p.muted', GUIDE[mode]),
      h('div.checklist', Object.values(items)),
      h('div', { style: { display: 'flex', gap: '10px', flexWrap: 'wrap' } }, startBtn,
        h('a.btn.btn-lg', { href: `#/learn/${mode}` }, '다른 과정')),
      h('p.muted', { style: { fontSize: '13px' } }, '조작: ', h('kbd', 'H'), ' 힌트 · ', h('kbd', 'R'), ' 다시 보기 · ', h('kbd', 'N'), ' 건너뛰기',
        mode === 'free_talk' ? [' · ', h('kbd', 'Enter'), ' 보내기'] : null, ' · ', h('kbd', 'Esc'), ' 끝내기'))));
    refresh();
  }

  async function start() {
    if (!session.startSession({ mode, scenario: id, title })) {
      toast('서버에 연결되지 않았습니다.', 'error');
      return;
    }
    showStudio();
    try {
      await camera.start();
      state.connection.camera = 'ok';
    } catch (e) {
      camOff.hidden = false;
      camOff.textContent = `카메라를 켤 수 없어요: ${e.message || e.name}. 브라우저의 카메라 권한을 확인하세요.`;
    }
  }

  // ── 학습 화면 ───────────────────────────────────────────────
  function showStudio() {
    clear(root);
    const speech = h('div.speech', '선생님이 준비 중이에요…');
    const glossRow = h('div.gloss-row');
    const badge = h('span.chip', 'AI 선생님');
    const demoNote = h('span.chip', { hidden: true, style: { marginLeft: '6px' } }, '이 단어는 시범 영상을 준비 중이에요');
    const stage = h('div.avatar-stage', h('div.stage-badge', badge, demoNote), h('div.stage-caption', glossRow, speech));

    const video = h('video', { autoplay: true, muted: true, playsinline: true });
    const canvas = h('canvas');
    camOff = h('div.cam-off', { hidden: true });
    const handsChip = h('span.chip', '손 인식 대기');
    const faceChip = h('span.chip', { title: '표정·머리 움직임 (비수지 신호)' }, '얼굴 대기');
    const fpsChip = h('span.chip.num', '0 fps');
    const live = h('div.live-word', { hidden: true });
    const confBar = h('i', { style: { width: '0%' } });
    const camWrap = h('div.camera-wrap', video, canvas, camOff, h('div.cam-hud', handsChip, faceChip, fpsChip), live);

    // 거울 모드: 선생님을 좌우로 뒤집어 보여 준다. 기본은 실제로 마주 본 모습(선생님 오른손이 화면 왼쪽).
    // 거울 모드에서는 선생님 오른손이 화면 오른쪽에 와서, 거울 보듯 같은 쪽 손으로 따라 하기 쉽다.
    const applyMirror = (on) => {
      stage.classList.toggle('mirrored', on);
      mirrorBtn.toggleAttribute('data-on', on);
      mirrorBtn.textContent = on ? '거울 모드 켬' : '거울 모드';
    };
    const mirrorBtn = h('button.chip.chip-btn', { title: '선생님을 좌우로 뒤집어 거울처럼 보기', onclick: () => {
      const on = !mirrorOn();
      saveSettings({ mirrorTutor: on });
      applyMirror(on);
    } }, '거울 모드');
    const target = h('div.target-card');
    const transcript = h('div.transcript');
    let thinking = null;   // 프리토킹: 선생님이 답을 만드는 동안 보이는 말풍선
    const buffer = h('div.buffer', '수어를 하면 여기에 단어가 모여요. 잠시 멈추면 선생님께 전달돼요.');
    const controls = h('div.controls',
      h('button.btn', { onclick: () => session.command('hint') }, icon('hint', 16), '힌트'),
      h('button.btn', { onclick: () => session.command('repeat') }, icon('repeat', 16), '다시 보기'),
      mode !== 'free_talk' ? h('button.btn', { onclick: () => session.command('skip') }, icon('skip', 16), '건너뛰기') : null);
    const compose = h('div.compose',
      mode === 'free_talk' ? [buffer, h('div.controls',
        h('button.btn.btn-primary', { onclick: () => session.command('submit') }, icon('send', 16), '보내기'),
        h('button.btn', { onclick: () => session.command('clear') }, icon('x', 16), '지우기'))] : null,
      controls,
      h('button.btn.btn-ghost.btn-danger', { onclick: finish }, icon('stop', 16), '수업 끝내기'));

    root.append(h('div.studio', { style: { position: 'relative' } },
      h('div.stage-col',
        h('div.panel-head', h('div.who', h('span.avatar-dot'), 'AI 선생님'), h('div.head-actions', mirrorBtn, h('span.chip.chip-brand', modeTitle(mode)))),
        stage),
      h('div.stage-col',
        h('div.panel-head', h('div.who', h('span.me-dot'), loadSettings().name || '나'), h('span.chip', title)),
        camWrap,
        h('div.signal', h('div.meter', h('span', '손 인식 신뢰도'), h('div.progress', confBar)))),
      h('aside.side', target, transcript, compose)));

    applyMirror(mirrorOn());
    createAvatarStage(stage, {
      onClip: (clip) => glossRow.querySelectorAll('.gloss').forEach((g) => g.toggleAttribute('data-active', g.dataset.clip === clip && !!clip)),
    }).then((a) => {
      avatar = a;
      badge.textContent = { web: 'AI 선생님 · 메타휴먼', live: 'AI 선생님 · 실시간' }[a.kind] || 'AI 선생님 · 준비 중';
      if (pendingClips) { a.play(pendingClips); pendingClips = null; }
      if (pendingDemo) { applyDemo(pendingDemo); pendingDemo = null; }
    });
    let pendingClips = null;
    let pendingDemo = null;
    // 단어/문장 모드: 지금 연습할 동작을 선생님이 잠깐씩 쉬며 계속 보여 준다
    const applyDemo = async (clips) => {
      if (!avatar) { pendingDemo = clips; return; }
      const n = await avatar.setDemo(clips);
      demoNote.hidden = mode === 'free_talk' || n > 0 || !clips;
    };
    camera = new CameraCapture(video, canvas);
    session.attachCamera(camera);

    // ── 서버 이벤트 → 화면 ──
    offs.push(on('tutor', (msg) => {
      speech.textContent = msg.text;
      clear(glossRow).append(...(msg.gloss || []).map((g, i) => h('span.gloss', { dataset: { clip: msg.avatar_commands?.[i]?.clip || '' } }, g)));
      const clips = (msg.avatar_commands || []).map((c) => c.clip);
      if (avatar) avatar.play(clips); else pendingClips = clips;
      // 표정 교정: 선생님이 올바른 표정을 잠깐 지어 보인다
      if (msg.face && avatar?.showExpression) {
        avatar.showExpression(msg.face);
        clearTimeout(faceTimer);
        faceTimer = setTimeout(() => avatar?.showExpression?.(null), 3000);
      }
    }));
    offs.push(on('transcript', (e) => {
      if (e.who === 'tutor') { thinking?.remove(); thinking = null; }
      const cls = e.who === 'me' ? 'me' : e.who === 'sys' ? 'sys' : `tutor${e.kind === 'feedback' || e.kind === 'hint' ? '.feedback' : e.kind === 'correct' ? '.correct' : ''}`;
      transcript.append(h(`div.bubble.${cls}`,
        e.who === 'tutor' ? h('span.k', KIND[e.kind] || '선생님') : null,
        e.who === 'me' ? [h('span.k', '내 수어'), `${e.text} `, h('small', { style: { opacity: 0.7 } }, `${Math.round((e.confidence || 0) * 100)}%`)] : e.text));
      transcript.scrollTop = transcript.scrollHeight;
    }));
    offs.push(on('recognition', (msg) => {
      const expected = state.session?.lesson?.target;
      const nextGloss = expected ? expected.gloss[expected.matched || 0] : null;
      const good = mode === 'free_talk' || !nextGloss || msg.text === nextGloss;
      live.hidden = false;
      live.dataset.state = good ? 'ok' : 'bad';
      live.replaceChildren(msg.text, h('small.num', `${Math.round(msg.confidence * 100)}%`));
      clearTimeout(live._t);
      live._t = setTimeout(() => { live.hidden = true; }, 1800);
    }));
    offs.push(on('lesson', (l) => {
      renderTarget(target, l, mode, (kind) => avatar?.showExpression?.(kind));
      if (mode !== 'free_talk') applyDemo(l.done ? [] : (l.target?.clips || []));
    }));
    offs.push(on('utterance', (u) => {
      clear(buffer);
      if (!u.gloss.length) buffer.append('수어를 하면 여기에 단어가 모여요. 잠시 멈추면 선생님께 전달돼요.');
      else buffer.append(...u.gloss.map((g) => h('span.gloss', g)), u.final ? h('span.muted', ' 전달됨') : null);
      if (u.thinking) {
        thinking?.remove();
        thinking = h('div.bubble.tutor.thinking', h('span.k', '선생님'), h('span.dots', h('i'), h('i'), h('i')));
        transcript.append(thinking);
        transcript.scrollTop = transcript.scrollHeight;
      }
    }));
    offs.push(on('face', (f) => {
      faceChip.textContent = f ? (f.label || '얼굴 인식 중') : '얼굴 대기';
      faceChip.className = `chip ${f?.label ? 'chip-ok' : ''}`;
    }));
    offs.push(on('hands', ({ right, left }) => {
      const n = (right ? 1 : 0) + (left ? 1 : 0);
      handsChip.textContent = n ? `손 ${n}개 인식 중` : '손 인식 대기';
      const c = Math.max(right?.confidence ?? 0, left?.confidence ?? 0);
      confBar.style.width = `${Math.round(c * 100)}%`;
    }));
    offs.push(on('fps', (f) => { fpsChip.textContent = `${f} fps`; }));
    offs.push(on('session', (s) => { if (!s.active && s === state.session && !root.querySelector('.result-overlay')) showResult(); }));

    const keys = (e) => {
      if (e.target instanceof Element && e.target.matches('input, textarea, select')) return;
      const k = e.key.toLowerCase();
      if (k === 'h') session.command('hint');
      else if (k === 'r') session.command('repeat');
      else if (k === 'n' && mode !== 'free_talk') session.command('skip');
      else if (e.key === 'Enter' && mode === 'free_talk') session.command('submit');
      else if (e.key === 'Escape') finish();
    };
    document.addEventListener('keydown', keys);
    offs.push(() => document.removeEventListener('keydown', keys));
  }

  // 오답노트의 '선생님 동작 보기': 아바타가 그 단어(문장)를 다시 수어한다
  function playTeacher(gloss, text) {
    fetch('/api/v1/avatar/say', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ gloss, text }) })
      .catch(() => toast('선생님 동작을 불러오지 못했어요.', 'error'));
    // 결과 창을 잠깐 흐리게 해서 뒤의 선생님이 보이게
    const ov = root.querySelector('.result-overlay');
    if (ov) { ov.style.transition = 'opacity .3s'; ov.style.opacity = '0.12'; setTimeout(() => { ov.style.opacity = ''; }, 5000); }
  }

  function finish() {
    session.endSession();
    camera?.stop();
  }

  function showResult() {
    const s = state.session;
    const l = s?.lesson;
    const correct = l?.correct ?? 0;
    const attempts = l?.attempts ?? 0;
    const secs = Math.round((Date.now() - (s?.startedAt || Date.now())) / 1000);
    const pct = attempts ? Math.round((correct / attempts) * 100) : 0;
    // 오답노트 · 내 동작 리플레이 · 텍스트 피드백 (서버 session_report, 수업 끝에 도착)
    const reportBox = h('div.report', h('p.muted', '오답노트를 만드는 중…'));
    if (s?.report) renderReport(reportBox, s.report, playTeacher);
    offs.push(on('report', (r) => renderReport(reportBox, r, playTeacher)));
    root.querySelector('.studio')?.append(h('div.result-overlay', h('div.card.result-card',
      h('div.eyebrow', '수업 결과'),
      h('h2', title),
      h('div.big.num', mode === 'free_talk' ? `${correct}턴` : `${pct}%`),
      h('p.muted', mode === 'free_talk' ? `선생님과 ${correct}번 주고받았어요 · ${Math.max(1, Math.round(secs / 60))}분`
        : `${attempts}번 시도 중 ${correct}번 정답 · ${Math.max(1, Math.round(secs / 60))}분`),
      s?.learned?.size ? h('div.gloss-row', [...s.learned].map((g) => h('span.gloss', { dataset: { done: '' } }, g))) : null,
      mode !== 'free_talk' ? reportBox : null,
      h('div', { style: { display: 'flex', gap: '8px', justifyContent: 'center', flexWrap: 'wrap' } },
        h('button.btn.btn-primary', { onclick: () => { avatar?.destroy(); avatar = null; showGate(); } }, '다시 하기'),
        h('a.btn', { href: `#/learn/${mode}` }, '다른 과정'),
        h('a.btn.btn-ghost', { href: '#/' }, '홈으로')))));
  }
}

const GUIDE = {
  word: '선생님의 시범을 보고 같은 동작을 카메라 앞에서 해 보세요. 손 전체가 화면에 들어오게 앉아 주세요.',
  sentence: '상대방의 말을 읽고, 대답할 문장을 수어 순서대로 표현하세요. 단어 하나를 마칠 때마다 잠깐 멈추면 정확도가 올라가요.',
  free_talk: '자유롭게 수어로 말하세요. 말을 마치고 2~3초 멈추면 선생님께 전달되고, 선생님이 수어와 자막으로 답해요.',
};

const KIND = { prompt: '선생님', correct: '정답', feedback: '교정', hint: '힌트', reply: '선생님' };

const FACE_LABEL = {
  yn: '예/아니오 질문', wh: '의문사 질문', neg: '부정', happy: '밝은 표정', sad: '슬픈 표정', sorry: '미안한 표정',
  angry: '화난 표정', fear: '겁먹은 표정', disgust: '싫은 표정', tired: '지친 표정', pain: '아픈 표정',
  surprise: '놀란 표정', emphasis: '강조',
};

/** 표정 안내 + '표정 보기' (누르는 동안 선생님이 그 표정을 지어 보인다) */
function faceNote(t, showFace) {
  let on = false, timer = 0;
  const btn = h('button.btn.btn-sm.face-btn', { type: 'button' }, '표정 보기');
  const stop = () => { on = false; clearTimeout(timer); showFace(null); btn.textContent = '표정 보기'; btn.removeAttribute('aria-pressed'); };
  btn.onclick = () => {
    if (on) return stop();
    on = true; showFace(t.face_kind); btn.textContent = '그만 보기'; btn.setAttribute('aria-pressed', 'true');
    timer = setTimeout(stop, 4000);
  };
  return h('div.face-note',
    h('div.face-head', h('span.face-tag', '표정'), h('b', FACE_LABEL[t.face_kind] || ''), t.face_kind ? btn : null),
    h('p', t.face));
}

function renderTarget(el, l, mode, showFace = () => {}) {
  clear(el);
  const pct = l.total ? Math.round(((l.step - (l.done ? 0 : 1)) / l.total) * 100) : 0;
  if (mode !== 'free_talk') {
    el.append(h('div.step-row', h('span.num', `${l.step} / ${l.total}`), h('div.progress', h('i', { style: { width: `${l.done ? 100 : pct}%` } })),
      h('span.num', l.attempts ? `정답 ${l.correct}` : '')));
  } else {
    el.append(h('div.step-row', h('span.chip', l.title), h('span.num', l.step ? `${l.step}번째 대화` : '대화 시작')));
  }
  if (l.partner_line) el.append(h('div.partner', h('b', mode === 'free_talk' ? '선생님: ' : '상대방: '), l.partner_line));
  const t = l.target;
  if (t) {
    if (mode === 'word') {
      el.append(h('div.eyebrow', '따라 할 단어'), h('div.word', t.text));
    } else {
      el.append(h('div.eyebrow', '표현할 문장'), h('div', { style: { fontSize: '18px', fontWeight: 700 } }, t.text),
        h('div.gloss-row', { style: { justifyContent: 'flex-start' } }, t.gloss.map((g, i) => h('span.gloss',
          { dataset: i < t.matched ? { done: '' } : i === t.matched ? { active: '' } : {} }, g))));
    }
    if (t.description && mode === 'word') el.append(h('div.desc', t.description));
    if (t.face && mode !== 'free_talk') el.append(faceNote(t, showFace));
  }
  if (l.done) el.append(h('span.chip.chip-ok', '이 과정을 모두 마쳤어요'));
}


/** 수업 결과 리포트: 전체 피드백 + 단어별 오답노트 (내 손 동작 리플레이, 바른 동작 설명, 선생님 동작 보기) */
function renderReport(box, r, playTeacher) {
  clear(box);
  box.append(h('div.eyebrow', { style: { marginTop: '12px' } }, '오답노트'), h('p', { style: { textAlign: 'left', fontSize: '14px' } }, r.feedback));
  for (const it of r.items || []) {
    const cv = h('canvas', { width: 180, height: 135, style: { background: 'var(--surface-sunken)', borderRadius: '8px', flex: 'none' } });
    replay(cv, it.replay);
    box.append(h('div.report-item', { style: { display: 'flex', gap: '12px', alignItems: 'flex-start', textAlign: 'left', padding: '10px 0', borderTop: '1px solid var(--line)' } },
      h('div', { style: { display: 'flex', flexDirection: 'column', gap: '4px', alignItems: 'center' } }, cv, h('small.muted', '내 동작 다시 보기')),
      h('div', { style: { flex: 1, minWidth: 0 } },
        h('div', { style: { display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' } },
          h('b', { style: { fontSize: '16px' } }, it.target),
          h(`span.chip${it.passed ? '.chip-ok' : ''}`, it.passed ? (it.wrong ? `${it.attempts}번 만에 통과` : '한 번에 통과') : `${it.attempts}번 시도 · 미통과`)),
        h('p', { style: { fontSize: '13px', margin: '6px 0' } }, it.tip),
        h('button.btn.btn-sm', { onclick: () => playTeacher(it.gloss, it.target) }, '선생님 동작 보기'))));
  }
}

const HAND_LINKS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];

/** 수업 중 저장한 2초 손 좌표(화면 기준 0~1)를 거울처럼 뒤집어 반복 재생 */
function replay(cv, rep) {
  // 손이 하나도 안 잡힌 프레임은 빼야 빈 화면이 깜빡이지 않는다
  const frames = (rep?.frames || []).filter(([r, l]) => r || l);
  const ctx = cv.getContext('2d');
  if (!frames.length) { ctx.fillStyle = '#888'; ctx.fillText('기록 없음', 60, 70); return; }
  let i = 0, attached = false, waits = 0;
  const draw = () => {
    // 캔버스는 결과창이 DOM 에 붙기 전에 만들어지므로, 붙을 때까지 기다렸다가 떨어지면 멈춘다
    if (cv.isConnected) attached = true;
    else if (attached || ++waits > 300) return;
    ctx.clearRect(0, 0, cv.width, cv.height);
    const [r, l] = frames[i % frames.length];
    [[r, '#2a9d8f'], [l, '#e76f51']].forEach(([pts, col]) => {
      if (!pts) return;
      const P = pts.map(([x, y]) => [(1 - x) * cv.width, y * cv.height]);
      ctx.strokeStyle = col; ctx.lineWidth = 2;
      HAND_LINKS.forEach(([a, b]) => { ctx.beginPath(); ctx.moveTo(...P[a]); ctx.lineTo(...P[b]); ctx.stroke(); });
      ctx.fillStyle = col; P.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(x, y, 2, 0, 7); ctx.fill(); });
    });
    i += 1;
    setTimeout(draw, 1000 / (rep.fps || 15));
  };
  draw();
}
