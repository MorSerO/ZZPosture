'use strict';
/* 正姿桌面端界面。数据都来自本机服务；令牌只在本次窗口里用。 */

const TOKEN = (() => {
  const url = new URL(location.href); const t = url.searchParams.get('t');
  if (t) { sessionStorage.setItem('posture-token', t); url.searchParams.delete('t'); history.replaceState(null, '', url.pathname); }
  return t || sessionStorage.getItem('posture-token') || '';
})();
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const withToken = p => p + (p.includes('?') ? '&' : '?') + 't=' + encodeURIComponent(TOKEN);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const SVG = 'http://www.w3.org/2000/svg';

async function api(path, { method = 'GET', body, raw, headers = {} } = {}) {
  const init = { method, headers: { 'X-Token': TOKEN, ...headers } };
  if (raw !== undefined) init.body = raw;
  else if (body !== undefined) { init.body = JSON.stringify(body); init.headers['Content-Type'] = 'application/json'; }
  const res = await fetch(path, init); let data = {};
  try { data = await res.json(); } catch { data = { error: res.status === 401 ? '令牌不对：请从桌面窗口打开这个页面' : `服务返回 ${res.status}` }; }
  if (!res.ok) { const e = new Error(data.error || `服务返回 ${res.status}`); e.consent = data.consent === false; throw e; }
  return data;
}

let toastTimer;
function toast(text, bad = false) {
  const t = $('#toast'); t.textContent = text; t.className = 'toast' + (bad ? ' bad' : '');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.add('hidden'), bad ? 6000 : 2800);
}

const NAMES = {
  inspect_photo: '看照片', describe_photo: '读图', set_scene: '判断场景', check_posture: '从头到脚检查', measure: '测量', diagnose: '查误差来源',
  reject_points: '作废点', view_region: '放大看', lookup: '查资料', submit_report: '提交报告', list_photos: '列出照片', start_analysis: '开始分析'
};
const POSTURE = { standing: '站', sitting: '坐', walking: '走', running: '跑', other: '其他' };
const VIEW = { front: '正面', back: '背面', side: '侧面', oblique: '斜侧' };
const FACING = { image_left: '朝画面左', image_right: '朝画面右', camera: '朝镜头', away: '背对镜头', unclear: '朝向不清', camera_or_away: '朝镜头或背对' };

const state = {
  files: [], selected: [], status: null, seq: 0,
  layers: { box: true, skeleton: true, points: true, circles: true, labels: false, face: false, zoom: false },
  stage: null,          // {owner, photos: [key], views: {key: view}, active: key}
  run: null, runs: {}, // run -> {source, photos, question, rows, done}
  busy: false, measuring: false, pendingAnalyse: false, historyRun: null, replayTimer: null
};

/* ---------------- 导航 ---------------- */
function show(view) {
  $$('.tab').forEach(b => b.classList.toggle('active', b.dataset.view === view));
  $$('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + view));
  if (view === 'history') loadHistory();
  if (view === 'settings') loadSettings();
  if (view === 'mcp') renderMcp();
}
$$('.tab').forEach(b => b.addEventListener('click', () => show(b.dataset.view)));

/* ---------------- 状态 ---------------- */
async function refreshStatus() {
  try { state.status = await api('/api/status'); } catch (e) { $('#engine-text').textContent = '连不上服务'; $('#engine-dot').className = 'dot bad'; return; }
  const s = state.status; const dot = $('#engine-dot');
  dot.className = 'dot ' + (s.state === 'ready' ? 'ok' : s.state === 'error' ? 'bad' : 'wait');
  $('#engine-text').textContent = s.state === 'ready' ? (s.device || '就绪') : s.state === 'error' ? '模型出错' : '载入模型';
  $('#engine-text').title = s.problem || '';
  state.busy = s.busy; syncButtons(); renderSys();
}
function syncButtons() {
  window.dispatchEvent(new Event('posture-view-changed'));
  const none = !state.selected.length; const block = state.busy || state.measuring;
  $('#btn-measure').disabled = none || block || state.status?.state !== 'ready';
  $('#btn-analyse').disabled = none || block;
  const canAsk = state.run && state.runs[state.run]?.done && !block && state.runs[state.run]?.source === 'desktop';
  $('#ask-input').disabled = $('#btn-ask').disabled = !canAsk;
}

/* ---------------- 照片 ---------------- */
async function loadPhotos(select = []) {
  try { state.files = (await api('/api/photos')).files; } catch (e) { toast(e.message, true); return; }
  for (const f of select) if (!state.selected.includes(f) && state.selected.length < 8) state.selected.push(f);
  state.selected = state.selected.filter(f => state.files.includes(f));
  renderStrip();
}
function renderStrip() {
  const strip = $('#strip'); strip.innerHTML = '';
  if (!state.files.length) { strip.innerHTML = '<div class="hint">照片文件夹是空的：点右边“添加照片”，或把照片拖进来</div>'; syncButtons(); return; }
  const files = [...state.selected, ...state.files.filter(f => !state.selected.includes(f))];
  for (const f of files) {
    const el = document.createElement('div'); el.className = 'thumb'; el.title = f;
    el.style.backgroundImage = `url("${withToken('/api/thumb?file=' + encodeURIComponent(f))}")`;
    const i = state.selected.indexOf(f);
    if (i >= 0) { el.classList.add('sel'); el.innerHTML = `<span class="n">${i + 1}</span>`; }
    el.addEventListener('click', () => {
      const k = state.selected.indexOf(f);
      if (k >= 0) state.selected.splice(k, 1); else if (state.selected.length < 8) state.selected.push(f); else toast('一次最多 8 张');
      renderStrip();
    });
    strip.appendChild(el);
  }
  syncButtons();
}
async function uploadFiles(files) {
  const added = [];
  for (const f of files) {
    if (!f.type.startsWith('image/')) continue;
    try { added.push((await api('/api/photos', { method: 'POST', raw: f, headers: { 'X-Filename': encodeURIComponent(f.name) } })).file); }
    catch (e) { toast(`${f.name}：${e.message}`, true); }
  }
  if (added.length) { await loadPhotos(added); toast(`已添加 ${added.length} 张（只保存像素，拍摄信息已去掉）`); }
}
$('#file-input').addEventListener('change', e => { uploadFiles([...e.target.files]); e.target.value = ''; });
for (const zone of [$('#stage'), $('#strip')]) {
  zone.addEventListener('dragover', e => { e.preventDefault(); $('#stage').classList.add('drop'); });
  zone.addEventListener('dragleave', () => $('#stage').classList.remove('drop'));
  zone.addEventListener('drop', e => { e.preventDefault(); $('#stage').classList.remove('drop'); uploadFiles([...e.dataTransfer.files]); });
}

/* ---------------- 本机拍摄 ---------------- */
const captureDialog = $('#camera-dialog');
const capturePage = $('#camera-page');
$('#btn-capture').onclick = () => {
  capturePage.src = '/static/capture/index.html?desktop';
  captureDialog.showModal();
};
captureDialog.onclose = () => { capturePage.src = 'about:blank'; };
window.addEventListener('message', async event => {
  if (!captureDialog.open || event.origin !== location.origin || event.source !== capturePage.contentWindow) return;
  const data = event.data;
  if (data?.type === 'capture-close') { captureDialog.close(); return; }
  if (data?.type !== 'capture-use' || !(data.blob instanceof Blob) || data.blob.type !== 'image/png') return;
  try {
    const uploaded = await api('/api/photos', {method:'POST', raw:data.blob, headers:{'X-Filename':'capture.png'}});
    if (state.selected.length >= 8 && !state.selected.includes(uploaded.file)) {
      toast('已保存到照片库。当前已选满 8 张，请手动切换。');
    } else {
      toast('已加入本机照片库，可以继续拍摄或选择分析。');
    }
    await loadPhotos([uploaded.file]);
    if (captureDialog.open) captureDialog.close();
  } catch (error) {
    capturePage.contentWindow.postMessage({type:'capture-error', message:error.message}, location.origin);
  }
});

/* ---------------- 只测量 ---------------- */
$('#btn-measure').addEventListener('click', async () => {
  state.measuring = true; syncButtons(); state.run = null; resetTimeline('只测量：没有用 LLM。左侧是模型的点、误差圈和程序的体态检查。'); clearReport();
  const views = {}; const keys = [];
  setStage({ owner: null, photos: [], views: {}, active: null }); veil('测量中…');
  try {
    for (const f of state.selected) {
      const v = await api('/api/measure', { method: 'POST', body: { file: f, posture: $('#posture').value } });
      const key = v.owner; views[key] = v; keys.push(key);
      setStage({ owner: 'measure', photos: keys, views, active: keys[0] });
    }
  } catch (e) { toast(e.message, true); }
  veil(null); state.measuring = false; syncButtons();
});

/* ---------------- LLM 分析 ---------------- */
$('#btn-analyse').addEventListener('click', () => startAnalyse());
async function startAnalyse() {
  const s = state.status || {};
  if (state.selected.length > 1 && !$('#same-person').checked) {
    toast('请仅选择一张照片，或确认是同一人同次拍摄。', true);
    return;
  }
  if (!s.consent) { state.pendingAnalyse = true; openTerms(); return; }
  if (s.needs_key && !s.has_key && !s.env_key) { toast('还没有 API 密钥：请在“设置”里输入', true); show('settings'); return; }
  state.busy = true; syncButtons();
  try {
    const { run } = await api('/api/analyse', { method: 'POST', body: { files: state.selected, same_person: $('#same-person').checked, question: $('#question').value.trim() } });
    if (state.run !== run) selectRun(run);
  } catch (e) { state.busy = false; syncButtons(); if (e.consent) { state.pendingAnalyse = true; openTerms(); } else toast(e.message, true); }
}
$('#btn-ask').addEventListener('click', ask);
$('#ask-input').addEventListener('keydown', e => { if (e.key === 'Enter') ask(); });
async function ask() {
  const q = $('#ask-input').value.trim(); if (!q || !state.run) return;
  try { await api('/api/ask', { method: 'POST', body: { run: state.run, question: q } }); $('#ask-input').value = ''; state.busy = true; syncButtons(); }
  catch (e) { toast(e.message, true); }
}

function selectRun(run) {
  state.run = run; const r = state.runs[run] || (state.runs[run] = { rows: [], photos: {}, source: 'desktop' });
  resetTimeline(); for (const row of r.rows) appendRow($('#timeline'), row, statsOf('main'));
  const keys = Object.keys(r.photos || {}); setStage({ owner: run, photos: keys, views: {}, active: keys[0] || null });
  keys.forEach(k => loadView(run, k)); clearReport(); if (r.report) showReport(run);
  show('analyse'); syncButtons();
}
async function loadView(owner, key) {
  try {
    const v = await api(`/api/view/${encodeURIComponent(owner)}/${encodeURIComponent(key)}`);
    if (state.stage?.owner === owner) { state.stage.views[key] = v; if (!state.stage.active) state.stage.active = key; renderStage(); }
  } catch { /* 记录不在内存里：只显示时间线和报告 */ }
}

/* ---------------- 照片画布 ---------------- */
function setStage(s) { state.stage = s; renderTabs(); renderStage(); }
function veil(text) {
  let v = $('#stage .busy-veil');
  if (!text) { v?.remove(); return; }
  if (!v) { v = document.createElement('div'); v.className = 'busy-veil'; $('#stage').appendChild(v); }
  v.textContent = text;
}
function renderTabs() {
  const tabs = $('#photo-tabs'); tabs.innerHTML = ''; const s = state.stage; if (!s || s.photos.length < 2) return;
  s.photos.forEach((k, i) => {
    const b = document.createElement('button'); b.textContent = s.views[k]?.file || (s.owner === 'measure' ? `照片 ${i + 1}` : k);
    b.className = k === s.active ? 'on' : ''; b.onclick = () => { s.active = k; renderTabs(); renderStage(); }; tabs.appendChild(b);
  });
}
$$('#toggles button').forEach(b => b.addEventListener('click', () => {
  const k = b.dataset.layer; state.layers[k] = !state.layers[k]; b.classList.toggle('on', state.layers[k]); renderStage();
}));

function el(name, attrs = {}, parent) {
  const n = document.createElementNS(SVG, name); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n); return n;
}
const COLOR = { L: '#4ea8ff', R: '#ff8a3d', C: '#4cd68a' };

function renderStage() {
  window.dispatchEvent(new Event('posture-view-changed'));
  const s = state.stage; const svg = $('#canvas'); const view = s && s.active ? s.views[s.active] : null;
  renderTabs(); renderResults(view);
  if (!view) {
    svg.classList.add('hidden'); $('#stage-empty').classList.toggle('hidden', !!(s && s.active));
    $('#scene-line').textContent = ''; return;
  }
  $('#stage-empty').classList.add('hidden'); svg.classList.remove('hidden'); svg.innerHTML = '';
  const [W, H] = view.size; const L = state.layers; const pts = view.points || [];
  let vb = [0, 0, W, H];
  if (L.zoom && pts.length) {
    const near = pts.filter(p => /^(F|C[0-6]$)/.test(p.id));
    const xs = near.map(p => p.x), ys = near.map(p => p.y);
    let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const side = Math.max(x1 - x0, y1 - y0) * 1.35 + 20; const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    vb = [cx - side / 2, cy - side / 2, side, side];
  }
  svg.setAttribute('viewBox', vb.join(' ')); svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
  el('image', { href: withToken(`/api/image/${encodeURIComponent(view.owner)}/${encodeURIComponent(view.photo)}`), x: 0, y: 0, width: W, height: H, preserveAspectRatio: 'none' }, svg);
  if (!view.ready) { $('#scene-line').textContent = '还没有选定人'; return; }
  const u = Math.max(vb[2], vb[3]) / 230; const byId = Object.fromEntries(pts.map(p => [p.id, p]));
  if (L.box && view.box) el('rect', { x: view.box[0], y: view.box[1], width: view.box[2], height: view.box[3], fill: 'none', stroke: 'rgba(255,255,255,.55)', 'stroke-width': u * .45, 'stroke-dasharray': `${u * 2} ${u * 1.5}` }, svg);
  const visible = p => !p.rejected && (p.id[0] !== 'F' || L.face || L.zoom);
  if (L.skeleton) for (const [a, b] of view.skeleton) {
    const p = byId[a], q = byId[b]; if (!p || !q || p.rejected || q.rejected) continue;
    el('line', { x1: p.x, y1: p.y, x2: q.x, y2: q.y, stroke: 'rgba(255,255,255,.7)', 'stroke-width': u * .5, 'stroke-linecap': 'round' }, svg);
  }
  if (L.circles) for (const p of pts) if (p.r && visible(p)) el('circle', { cx: p.x, cy: p.y, r: p.r, fill: COLOR[p.side] + '14', stroke: COLOR[p.side], 'stroke-opacity': .65, 'stroke-width': u * .3 }, svg);
  if (L.points) for (const p of pts) {
    if (!visible(p) && !p.rejected) continue;
    const r = p.id[0] === 'F' ? u * .55 : p.id[0] === 'G' ? u * .65 : u;
    const dot = p.rejected
      ? el('path', { d: `M${p.x - r} ${p.y - r}L${p.x + r} ${p.y + r}M${p.x + r} ${p.y - r}L${p.x - r} ${p.y + r}`, stroke: '#ff5d6c', 'stroke-width': u * .5 }, svg)
      : el(p.id[0] === 'G' ? 'rect' : 'circle', p.id[0] === 'G' ? { x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r, fill: '#9aa5b5', stroke: '#000', 'stroke-width': u * .15 }
        : { cx: p.x, cy: p.y, r, fill: COLOR[p.side], stroke: '#000', 'stroke-width': u * .15 }, svg);
    dot.style.cursor = 'crosshair'; dot.addEventListener('mousemove', e => tip(e, p)); dot.addEventListener('mouseleave', () => $('#tip').classList.add('hidden'));
    if (L.labels) { const t = el('text', { x: p.x + r * 1.3, y: p.y - r, fill: COLOR[p.side] || '#ccc', 'font-size': u * 2.6, 'font-family': 'Consolas, monospace', 'paint-order': 'stroke', stroke: '#000', 'stroke-width': u * .5 }, svg); t.textContent = p.id; }
  }
  const sc = view.scene;
  $('#scene-line').textContent = sc ? `${POSTURE[sc.posture] || sc.posture} · ${VIEW[sc.view] || sc.view}${sc.view === 'side' ? ' · ' + (FACING[sc.facing] || '') : ''}${view.guessed?.view ? '（程序推断）' : ''}` : '还没有判断场景';
}
function tip(e, p) {
  const t = $('#tip'); const box = $('#stage').getBoundingClientRect();
  t.innerHTML = `<b>${esc(p.id)}</b>${esc(p.name || '')}${p.p != null ? ` · 把握 ${(p.p * 100).toFixed(0)}%` : ''}${p.r ? ` · 半径 ${p.r}px` : ''}${p.rejected ? ' · 已作废' : ''}`;
  t.style.left = (e.clientX - box.left + 14) + 'px'; t.style.top = (e.clientY - box.top + 10) + 'px'; t.classList.remove('hidden');
}

/* ---------------- 测量和检查结果 ---------------- */
function renderResults(view) {
  const box = $('#results'); box.innerHTML = '';
  if (!view || !view.ready) return;
  const q = view.quality?.notes?.length ? `<div class="check"><span class="part">画质</span><div class="says">${esc(view.quality.notes.join('；'))}</div><span></span></div>` : '';
  if (view.checkup?.length) {
    box.insertAdjacentHTML('beforeend', `<div class="group-title">从头到脚</div>${q}`);
    const order = { off: 0, conflict: 1, possible: 2, fine: 3, ok: 4, uncertain: 5, lost: 6 };
    const statusLabel = { conflict: '视角冲突', possible: '可能 · 约七成把握', uncertain: '分不清', lost: '无法测量' };
    for (const c of [...view.checkup].sort((a, b) => order[a.state] - order[b.state] || (b.rank || 0) - (a.rank || 0))) {
      const pill = c.state === 'off' ? `<span class="pill off">${esc(c.amount_text || '')}${c.sure_text ? ' · ' + esc(c.sure_text) : ''}</span>` : c.state === 'ok' ? '<span class="pill ok">正常</span>' : c.state === 'fine' ? '<span class="pill ok">未见明显</span>' : `<span class="pill lost">${esc(statusLabel[c.state] || '待复核')}</span>`;
      box.insertAdjacentHTML('beforeend', `<div class="check"><span class="part">${esc(c.part)}</span><div><div class="says">${esc(c.name)}：${esc(c.says)}${c.value ? ' <span class="muted">' + esc(c.value) + '</span>' : ''}</div>${c.fix ? `<div class="fix">${esc(c.fix)}</div>` : ''}</div>${pill}</div>`);
    }
  } else if (q) box.insertAdjacentHTML('beforeend', `<div class="group-title">画质</div>${q}`);
  if (view.measures?.length) {
    box.insertAdjacentHTML('beforeend', '<div class="group-title">全部测量</div>');
    for (const m of view.measures) {
      const row = document.createElement('div'); row.className = 'meas';
      row.innerHTML = `<div><div class="name">${esc(m.name)}</div><div class="sub"><span class="st-${esc(m.status)}">${esc(m.verdict || m.status_text || '')}</span>${m.direction ? ' · ' + esc(m.direction) : ''}${m.reason ? ' · ' + esc(m.reason) : ''}</div>${m.text ? `<div class="num">${esc(m.text)}</div>` : ''}</div>`;
      row.appendChild(rangeBar(m)); box.appendChild(row);
    }
  }
}
function rangeBar(m) {
  const s = document.createElementNS(SVG, 'svg'); s.setAttribute('class', 'rangebar'); s.setAttribute('viewBox', '0 0 160 26');
  if (m.value == null || m.range95 == null) return s;
  const zero = ['clear_difference', 'likely_difference', 'possible_difference', 'not_distinguishable'].includes(m.status);
  const v = m.value, span = Math.max(Math.abs(v) + m.range95, zero ? m.range95 * 1.2 : 0, 1e-6) * 1.15;
  const lo = zero ? -span : v - span, hi = zero ? span : v + span; const X = x => 6 + (x - lo) / (hi - lo) * 148;
  el('line', { x1: 6, y1: 13, x2: 154, y2: 13, stroke: '#2f3744', 'stroke-width': 1 }, s);
  [['range95', .18], ['range80', .32], ['range50', .55]].forEach(([k, o]) => m[k] != null && el('rect', { x: X(v - m[k]), y: 7, width: Math.max(1, X(v + m[k]) - X(v - m[k])), height: 12, rx: 3, fill: '#3dd6b5', 'fill-opacity': o }, s));
  if (zero) el('line', { x1: X(0), y1: 3, x2: X(0), y2: 23, stroke: '#8a92a0', 'stroke-width': 1, 'stroke-dasharray': '2 2' }, s);
  el('circle', { cx: X(v), cy: 13, r: 3.2, fill: '#fff' }, s);
  const t = el('title', {}, s); t.textContent = `数值 ${v}，95% 范围 ±${m.range95}，80% ±${m.range80 ?? '-'}，50% ±${m.range50 ?? '-'}${zero ? '；虚线是左右对称的 0' : ''}`;
  return s;
}

/* ---------------- 时间线 ---------------- */
function statsOf(where) { return where === 'main' ? (state.mainStats ||= blankStats()) : (state.historyStats ||= blankStats()); }
function blankStats() { return { turns: 0, tools: 0, bad: 0, input: 0, output: 0, cached: 0, elapsed: 0 }; }
function resetTimeline(note) {
  $('#timeline').innerHTML = note ? `<div class="placeholder">${esc(note)}</div>` : ''; state.mainStats = blankStats(); drawStats($('#stats'), state.mainStats);
}
function drawStats(target, s) {
  target.innerHTML = s.turns || s.tools ? `<span><b>${s.turns}</b> 轮</span><span><b>${s.tools}</b> 次工具</span><span class="${s.bad ? 'bad' : ''}"><b>${s.bad}</b> 次打回</span><span><b>${(s.input / 1000).toFixed(1)}k</b> 输入</span><span><b>${s.elapsed.toFixed(0)}</b> 秒</span>` : '';
}
function short(v, n = 120) { const s = typeof v === 'string' ? v : JSON.stringify(v); return s.length > n ? s.slice(0, n) + '…' : s; }

function describe(row) {
  const a = row.arguments || {}, r = row.result || {}; let body = '', call = '', cls = 'tool';
  const photo = a.photo ? `<span class="chip">${esc(a.photo)}</span>` : '';
  switch (row.name) {
    case 'inspect_photo': body = r.people ? `检测到 ${r.people.length} 人` + (r.quality?.notes?.length ? '；' + r.quality.notes.join('；') : '') : ''; break;
    case 'describe_photo': body = `<div class="say">${esc(a.doing)}</div><div class="chips">${[a.activity, a.looking, a.legs, a.moment].filter(Boolean).map(x => `<span class="chip">${esc(x)}</span>`).join('')}</div>`; break;
    case 'set_scene':
      body = `${POSTURE[a.posture] || a.posture} · ${VIEW[a.view] || a.view}${a.facing ? ' · ' + (FACING[a.facing] || a.facing) : ''}<div class="say">${esc(a.evidence || '')}</div>`;
      if (r.accepted === false) { cls = 'bad'; call = `<div class="callout bad">程序要求重看：${esc(r.conflict)}</div>`; }
      else if (r.accepted) body += `<div class="chips">${(r.primary || []).map(m => `<span class="chip">${esc(m.name)}</span>`).join('')}</div>`;
      break;
    case 'check_posture': {
      const off = (r.results || []).filter(x => x.how_much);
      body = off.length ? off.map(x => `<div class="say">· ${esc(x.item)}：${esc(x.result)}（${esc(x.how_much)}，${esc(x.sureness)}）</div>`).join('') : `查了 ${(r.results || []).length} 项，没有明显的问题`; break;
    }
    case 'measure': body = (r.results || []).map(x => `<div class="say">· ${esc(x.name || x.measure)}：${esc(x.text || '')} <span class="st-${esc(x.status)}">${esc(x.verdict || x.reason || x.error || '')}</span></div>`).join(''); break;
    case 'reject_points': body = `${(a.points || []).join('、')}：${esc(a.reason)}`; cls = 'warn'; break;
    case 'view_region': body = a.part ? `部位 ${esc(a.part)}` : `点 ${(a.points || []).join('、')}`; break;
    case 'diagnose': body = `指标 ${esc(a.measure)}`; break;
    case 'lookup': body = esc(a.topic); break;
    case 'submit_report':
      if (r.accepted) { cls = 'good'; call = '<div class="callout good">报告通过程序检查，数字已由程序填入</div>'; }
      else if (r.problems) { cls = 'bad'; call = `<div class="callout bad">报告被打回：<ul>${r.problems.map(p => `<li>${esc(p)}</li>`).join('')}</ul></div>`; }
      break;
    default: body = esc(short(a));
  }
  if (row.failed) { cls = 'bad'; call = `<div class="callout bad">${esc(r.error || '调用失败')}</div>`; }
  return { cls, who: NAMES[row.name] || row.name, html: `${photo}<div class="body">${body}</div>${call}` };
}

function appendRow(box, row, stats) {
  if (box.firstElementChild?.classList.contains('placeholder')) box.innerHTML = '';
  const div = document.createElement('div'); let cls = '', who = '', html = '';
  stats.elapsed = Math.max(stats.elapsed, row.elapsed_s || 0);
  switch (row.event) {
    case 'llm':
      stats.turns++; for (const k of ['input', 'output', 'cached']) stats[k] += row.usage?.[k] || 0;
      cls = 'llm'; who = `LLM · 第 ${row.turn} 轮`;
      html = (row.text ? `<div class="say">${esc(row.text)}</div>` : '') + (row.calls?.length ? `<div class="chips">${row.calls.map(c => `<span class="chip">${esc(NAMES[c] || c)}</span>`).join('')}</div>` : '') + (row.note === 'cut' ? '<div class="callout warn">输出被长度上限截断</div>' : '');
      break;
    case 'tool': {
      stats.tools++; const d = describe(row); cls = d.cls; who = d.who; html = d.html;
      if (cls === 'bad') stats.bad++; break;
    }
    case 'reminder': cls = 'warn'; who = '程序提醒'; html = '<div class="body">LLM 没有调用工具也没交报告，程序提醒它继续</div>'; break;
    case 'rejected': stats.bad++; cls = 'bad'; who = '回答被打回'; html = `<div class="callout bad"><ul>${(row.problems || []).map(p => `<li>${esc(p)}</li>`).join('')}</ul></div>`; break;
    case 'answer': cls = row.failed ? 'bad' : 'good'; who = '追问'; html = `<div class="body">问：${esc(row.question)}</div><div class="answer">${esc(row.text)}</div>`; break;
    case 'fallback': stats.bad++; cls = 'bad'; who = '改用固定模板'; html = '<div class="callout bad">LLM 没交出通过检查的报告，程序按测量结果生成报告</div>'; break;
    case 'error': cls = 'bad'; who = '出错'; html = `<div class="callout bad">${esc(row.error)}</div>`; break;
    case 'usage': return drawStats(box === $('#timeline') ? $('#stats') : $('#history-stats') || document.createElement('div'), stats);
    default: who = row.event; html = `<div class="body">${esc(short(row))}</div>`;
  }
  div.className = 'ev ' + cls;
  div.innerHTML = `<div class="head"><span class="who">${esc(who)}</span><span class="when">${(row.elapsed_s ?? 0).toFixed(1)}s</span></div>${html}`;
  box.appendChild(div); box.scrollTop = box.scrollHeight;
  drawStats(box === $('#timeline') ? $('#stats') : ($('#history-stats') || document.createElement('div')), stats);
}

/* ---------------- 报告 ---------------- */
function clearReport() { $('#report').removeAttribute('src'); $('#report-empty').classList.remove('hidden'); $('#report-open').classList.add('hidden'); }
function showReport(run) {
  window.dispatchEvent(new Event('posture-view-changed'));
  const url = withToken(`/api/runs/${encodeURIComponent(run)}/files/report.html`);
  $('#report').src = url; $('#report-empty').classList.add('hidden'); const a = $('#report-open'); a.href = url; a.classList.remove('hidden');
}

/* ---------------- 实时事件 ---------------- */
function connect() {
  const es = new EventSource(withToken('/events?since=' + state.seq));
  es.onmessage = e => { const item = JSON.parse(e.data); if (item.seq <= state.seq) return; state.seq = item.seq; handle(item); };
  es.onerror = () => { es.close(); setTimeout(connect, 1500); };
}
function handle(item) {
  const r = item.run ? (state.runs[item.run] ||= { rows: [], photos: {}, source: item.source || 'desktop' }) : null;
  switch (item.kind) {
    case 'status': refreshStatus(); break;
    case 'run':
      Object.assign(r, { source: item.source, photos: item.photos, question: item.question });
      if (item.source === 'desktop' || $('#view-analyse').classList.contains('active') && !state.busy && !state.measuring) selectRun(item.run);
      renderMcp(); break;
    case 'log':
      r.rows.push(item.row);
      if (item.run === state.run) appendRow($('#timeline'), item.row, statsOf('main'));
      break;
    case 'photo': if (item.run === state.run) loadView(item.run, item.photo); break;
    case 'report': r.report = true; if (item.run === state.run) showReport(item.run); break;
    case 'job':
      if (item.state === 'started') state.busy = true;
      else {
        state.busy = false;
        if (item.what === 'analyse') {
          r.done = true;
          if (item.report && !r.report) {
            r.report = true;
            if (item.run === state.run) showReport(item.run);
          }
        }
        if (item.state === 'failed') toast('出错了：' + item.error, true);
        else if (item.what === 'analyse' && item.run === state.run) toast(item.report ? '分析完成' : '分析结束');
        if (item.run === state.run && item.state === 'failed') appendRow($('#timeline'), { event: 'error', elapsed_s: 0, error: item.error }, statsOf('main'));
      }
      syncButtons(); break;
  }
}

/* ---------------- 历史 ---------------- */
async function loadHistory() {
  const list = $('#run-list'); let runs;
  try { runs = (await api('/api/runs')).runs; } catch (e) { list.innerHTML = `<div class="placeholder">${esc(e.message)}</div>`; return; }
  list.innerHTML = runs.length ? '' : '<div class="placeholder">还没有记录。</div>';
  for (const r of runs) {
    const d = document.createElement('div'); d.className = 'run' + (r.run === state.historyRun ? ' sel' : '');
    const tok = r.usage?.input ? `${(r.usage.input / 1000).toFixed(0)}k token` : '';
    d.innerHTML = `<div class="id">${esc(r.run)}</div><div class="doing">${esc(r.doing || (r.report ? '有报告' : '没有报告'))}</div><div class="meta"><span>${r.turns} 轮</span>${r.rejected ? `<span class="bad">打回 ${r.rejected}</span>` : ''}<span>${tok}</span>${r.source === 'mcp' ? '<span>MCP</span>' : ''}${r.report ? '<span>报告</span>' : ''}</div>`;
    d.onclick = () => openRun(r.run); list.appendChild(d);
  }
}
async function openRun(run) {
  state.historyRun = run; $$('#run-list .run').forEach(x => x.classList.toggle('sel', x.querySelector('.id').textContent === run));
  clearTimeout(state.replayTimer); const box = $('#run-detail'); let d;
  try { d = await api('/api/runs/' + encodeURIComponent(run)); } catch (e) { box.innerHTML = `<div class="placeholder">${esc(e.message)}</div>`; return; }
  box.innerHTML = `<div class="panel-head"><div class="title">${esc(run)}</div><div class="stats" id="history-stats"></div>
      <button class="ghost" id="h-replay">回放过程</button>${d.live ? '<button class="ghost" id="h-open">在分析页打开</button>' : ''}</div>
    <div class="detail-left" style="display:flex;flex-direction:column;min-height:0">
      <div class="overlays">${d.overlays.map(n => `<img src="${withToken(`/api/runs/${encodeURIComponent(run)}/files/${n}`)}" title="${n}">`).join('') || '<span class="muted">没有叠加图</span>'}</div>
      <div class="timeline" id="h-timeline"></div></div>
    <div class="detail-right">${d.report ? `<div class="report-box"><iframe src="${withToken(`/api/runs/${encodeURIComponent(run)}/files/report.html`)}"></iframe></div>` : '<div class="placeholder">这次没有通过检查的报告。</div>'}</div>`;
  const draw = rows => { state.historyStats = blankStats(); $('#h-timeline').innerHTML = ''; rows.forEach(r => appendRow($('#h-timeline'), r, statsOf('history'))); };
  draw(d.rows);
  $('#h-replay').onclick = () => {
    clearTimeout(state.replayTimer); state.historyStats = blankStats(); $('#h-timeline').innerHTML = ''; let i = 0;
    const step = () => { if (i >= d.rows.length || state.historyRun !== run) return; appendRow($('#h-timeline'), d.rows[i++], statsOf('history')); state.replayTimer = setTimeout(step, 420); };
    step();
  };
  if (d.live) $('#h-open').onclick = () => { const r = state.runs[run] ||= { rows: d.rows, source: d.source }; r.rows = d.rows; r.photos = d.photos; r.report = d.report; r.done = true; selectRun(run); };
  $$('.overlays img', box).forEach(img => img.onclick = () => window.open(img.src, '_blank'));
}

/* ---------------- MCP ---------------- */
function renderMcp() {
  const url = location.origin + '/mcp'; $('#mcp-url').textContent = url;
  $('#cc-http').textContent = `claude mcp add --transport http zzposture ${url}`;
  $('#json-http').textContent = JSON.stringify({ mcpServers: { zzposture: { type: 'http', url } } }, null, 2);
  const folder = state.status?.photos_folder || ''; const m = folder.match(/^\/mnt\/([a-z])\/(.*)\/photos$/);
  const win = m ? `${m[1].toUpperCase()}:\\${m[2].replace(/\//g, '\\')}` : '<项目文件夹>';
  $('#cc-stdio').textContent = `claude mcp add zzposture -- wsl.exe --cd "${win}" -e .venv/bin/python -B -m posture_harness serve`;
  const box = $('#mcp-runs'); const runs = Object.entries(state.runs).filter(([, r]) => r.source === 'mcp');
  if (!runs.length) return;
  box.innerHTML = '';
  for (const [id, r] of runs.reverse()) {
    const d = document.createElement('div'); d.className = 'run';
    d.innerHTML = `<div class="id">${esc(id)}</div><div class="doing">${esc(Object.values(r.photos || {}).join('、'))}${r.question ? ' · ' + esc(r.question) : ''}</div>`;
    d.onclick = () => selectRun(id); box.appendChild(d);
  }
}
$$('.copy').forEach(b => b.addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($('#' + b.dataset.copy).textContent); toast('已复制'); } catch { toast('复制失败，请手动选中复制', true); }
}));

/* ---------------- 设置 ---------------- */
async function loadSettings() {
  try {
    const s = await api('/api/settings');
    $('#s-provider').value = s.provider; $('#s-model').value = s.model || ''; $('#s-base').value = s.base_url || ''; $('#s-env').value = s.api_key_env || ''; $('#s-effort').value = s.effort || '';
  } catch (e) { toast(e.message, true); }
  refreshStatus();
}
$('#s-save').addEventListener('click', async () => {
  try {
    await api('/api/settings', { method: 'PUT', body: { provider: $('#s-provider').value, model: $('#s-model').value.trim(), base_url: $('#s-base').value.trim(), api_key_env: $('#s-env').value.trim(), effort: $('#s-effort').value.trim() } });
    $('#s-msg').textContent = '已保存'; refreshStatus();
  } catch (e) { $('#s-msg').textContent = ''; toast(e.message, true); }
});
$('#k-save').addEventListener('click', async () => {
  const k = $('#k-key').value.trim(); if (!k) return;
  try { await api('/api/key', { method: 'POST', body: { key: k } }); $('#k-key').value = ''; $('#k-msg').textContent = '已在内存里，可以分析了'; refreshStatus(); } catch (e) { toast(e.message, true); }
});
$('#k-clear').addEventListener('click', async () => { await api('/api/key', { method: 'DELETE' }); $('#k-msg').textContent = '已清除'; refreshStatus(); });
function renderSys() {
  const s = state.status; if (!s) return;
  const rows = [['版本', s.version], ['模型', s.state === 'ready' ? '已载入' : s.state === 'error' ? '出错：' + (s.problem || '') : '载入中'], ['计算设备', s.device || '—'],
    ['用户协议', s.consent ? '已同意' : '未同意'], ['LLM', `${s.llm.provider} · ${s.llm.model}`], ['地址', s.llm.base_url || '官方地址'],
    ['密钥', !s.needs_key ? '本机模型，不需要' : s.has_key ? '已在内存里' : s.env_key ? '使用环境变量 ' + s.llm.api_key_env : '没有'], ['照片文件夹', s.photos_folder]];
  $('#sys').innerHTML = rows.map(([k, v]) => `<span class="k">${esc(k)}</span><span class="v">${esc(v)}</span>`).join('');
}

/* ---------------- 用户协议 ---------------- */
async function openTerms() {
  try {
    const t = await api('/api/consent'); $('#terms-text').textContent = t.text;
    $('#terms-state').textContent = t.given ? '你已经同意过这份协议' : '同意后，原图会发给你选择的 LLM 服务';
    $('#terms-input').classList.toggle('hidden', t.given); $('#terms-agree').classList.toggle('hidden', t.given);
    $('#terms-modal').classList.remove('hidden'); if (!t.given) $('#terms-input').focus();
  } catch (e) { toast(e.message, true); }
}
$('#btn-terms').addEventListener('click', openTerms);
$$('[data-close]').forEach(b => b.addEventListener('click', () => { $('#terms-modal').classList.add('hidden'); state.pendingAnalyse = false; }));
$('#terms-agree').addEventListener('click', async () => {
  try {
    await api('/api/consent', { method: 'POST', body: { typed: $('#terms-input').value } });
    $('#terms-modal').classList.add('hidden'); $('#terms-input').value = ''; toast('已记录同意'); await refreshStatus();
    if (state.pendingAnalyse) { state.pendingAnalyse = false; startAnalyse(); }
  } catch (e) { toast(e.message, true); }
});

/* 照片拖到别处时不要让窗口去打开那个文件 */
document.addEventListener('dragover', e => e.preventDefault());
document.addEventListener('drop', e => e.preventDefault());

/* ---------------- 启动 ---------------- */
refreshStatus(); loadPhotos(); connect(); renderMcp();
setInterval(() => { if (state.status?.state === 'loading') refreshStatus(); }, 3000);
