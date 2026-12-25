import {change, formatChange, reading, sameUnit, series} from './trend.mjs';

const root = '/api/profiles';
const dialog = $('#pf-dialog');
const form = $('#pf-form');
let people = [], records = [], profile = null, current = null, base = null;
let mode, pending, metric = 'shoulder_line', requestId = 0, photoRequest = 0;
let today, saving = false;
const recordPath = (person, id) => root + '/' + person + '/records' + (id ? '/' + id : '');
const source = r => withToken(recordPath(profile.id,r.id) + '/image');
const option = (label,id) => new Option(label,id);
const selectedView = () => state.stage?.views[state.stage.active];

function sceneName(scene) {
  const parts = [POSTURE[scene.posture],VIEW[scene.view]];
  if (scene.view === 'side') parts.push(FACING[scene.facing]);
  if (scene.mirrored) parts.push('镜像');
  if (scene.mirrored == null) parts.push('镜像未确认');
  return parts.filter(Boolean).join(' · ');
}

function syncSave() {
  const v = selectedView();
  const ready = v?.ready && v.scene && v.measures?.length && !state.measuring && !state.busy;
  const finished = state.stage?.owner === 'measure' || state.runs[state.run]?.report;
  $('#pf-save').disabled = !(ready && finished);
}

async function getPeople() {
  const result = await api(root);
  people = result.profiles;
  today = result.today;
}

async function openProfiles(id = profile?.id, selected = null) {
  const ticket = ++requestId;
  photoRequest++;
  records = [];
  base = current = null;
  $('#pf-list').replaceChildren();
  $('#pf-photos').replaceChildren();
  $('#pf-work').hidden = true;
  $('#pf-empty').hidden = false;
  $('#pf-empty').textContent = '读取档案中…';
  $('#pf-edit').disabled = true;
  try {
    await getPeople();
    if (requestId !== ticket) return;
    profile = people.find(p => p.id === id) || people[0] || null;
    $('#pf-person').replaceChildren(...people.map(p => option(p.name,p.id)));
    $('#pf-person').hidden = !profile;
    $('#pf-edit').disabled = !profile;
    $('#pf-retest').textContent = profile ? '去复测' : '去测量';
    if (!profile) {
      $('#pf-empty').textContent = '新建个人档案，再从分析页将测量结果存入档案。';
      return;
    }
    $('#pf-person').value = profile.id;
    const result = await api(recordPath(profile.id));
    if (requestId !== ticket) return;
    records = result.records;
    if (!records.length) {
      $('#pf-empty').textContent = '这个档案还没有记录。完成测量后，在分析页选择“存入档案”。';
      return;
    }
    $('#pf-empty').hidden = true;
    $('#pf-work').hidden = false;
    $('#pf-count').textContent = records.length + ' 次';
    $('#pf-goal').textContent = profile.goal;
    $('#pf-goal').hidden = !profile.goal;
    selectRecord(selected || records.at(-1).id);
  } catch (e) {
    if (requestId === ticket) $('#pf-empty').textContent = e.message;
  }
}

function recordName(record) {
  return record.date + ' · #' + (records.indexOf(record)+1);
}

function selectRecord(id) {
  current = records.find(r => r.id === id) || records.at(-1);
  const previous = series(records.slice(0,records.indexOf(current)),current);
  base = previous[0] || null;
  const baseline = $('#pf-base');
  baseline.replaceChildren(...previous.map(r => option(recordName(r),r.id)));
  if (!base) baseline.add(option('暂无可比记录',''));
  baseline.disabled = !base;
  $('#pf-current').replaceChildren(...records.map(r => option(recordName(r),r.id)));
  $('#pf-current').value = current.id;
  $('#pf-mix').disabled = !base;
  if (!base) $('#pf-mix').checked = false;
  const list = $('#pf-list');
  list.replaceChildren();
  for (const r of [...records].reverse()) {
    const button = document.createElement('button');
    button.className = 'pf-entry';
    button.setAttribute('aria-pressed',String(r.id === current.id));
    button.innerHTML = `<img alt="" loading="lazy" src="${source(r)}">
      <span><strong>${esc(recordName(r))}</strong><small>${esc(sceneName(r.scene))}</small>
      ${r.note ? '<small>'+esc(r.note)+'</small>' : ''}</span>`;
    button.onclick = () => selectRecord(r.id);
    list.appendChild(button);
  }
  render();
}

function render() {
  $('#pf-caption').innerHTML = `<div><b>${esc(sceneName(current.scene))}</b> · Flash ${esc(current.model?.slice(0,8) || '未知版本')}
    ${current.note ? '<div>'+esc(current.note)+'</div>' : ''}</div>
    <span class="grow"></span>
    ${current.source ? '<button class="ghost" id="pf-report">原报告</button>' : ''}
    <button class="ghost" id="pf-edit-entry">编辑记录</button>`;
  $('#pf-edit-entry').onclick = () => editor('record');
  if (current.source) $('#pf-report').onclick = () => {
    show('history');
    openRun(current.source);
  };
  const candidates = new Map();
  for (const record of series(records,current)) {
    for (const m of record.measures) if (m.unit) candidates.set(m.measure,m.name);
  }
  const dropdown = $('#pf-metric');
  dropdown.replaceChildren(...Array.from(candidates, ([key,name]) => option(name,key)));
  if (!candidates.has(metric)) metric = dropdown.value;
  dropdown.value = metric;
  renderPhotos();
  renderMetrics();
}

function drawSnapshot(svg, record, detail, overlay, color) {
  const [w,h] = detail.size;
  const [x,y,bw,bh] = detail.box;
  const group = el('g', {}, svg);
  if (overlay) {
    // Centre the person and normalise size, preserving aspect ratio, roll and laterality.
    const scale = Math.min(820/bw,900/bh);
    group.setAttribute('transform',`translate(500 500) scale(${scale}) translate(${-x-bw/2} ${-y-bh/2})`);
  } else svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
  el('image',{href:source(record),width:w,height:h,preserveAspectRatio:'none'},group);
  if ($('#pf-bones').checked) {
    const pts = detail.points.filter(p => !p.rejected);
    const byId = new Map(pts.map(p => [p.id,p]));
    const u = Math.max(w,h)/290;
    for (const [a,b] of detail.skeleton) {
      const v=byId.get(a), q=byId.get(b);
      if (v && q) el('line',{x1:v.x,y1:v.y,x2:q.x,y2:q.y,stroke:color,'stroke-width':u*1.3},group);
    }
    for (const p of pts) {
      el('circle',{cx:p.x,cy:p.y,r:u*(p.id.startsWith('F') ? 0.6 : 1.35),fill:color,stroke:'#101821','stroke-width':u*.25},group);
    }
  }
  return group;
}

async function renderPhotos() {
  const ticket = ++photoRequest;
  const container = $('#pf-photos');
  const mix = !!base && $('#pf-mix').checked;
  const pair = base ? [base,current] : [current];
  $('#pf-opacity-row').hidden = !mix;
  container.classList.toggle('single',mix || !base);
  container.textContent = '加载留档照片…';
  try {
    const details = await Promise.all(pair.map(r => api(recordPath(profile.id,r.id))));
    if (ticket !== photoRequest) return;
    container.replaceChildren();
    let svg;
    pair.forEach((r,i) => {
      const isBase = r === base, color = isBase ? '#78aefb' : '#45dec0';
      if (!mix || !i) {
        const pane = document.createElement('div');
        pane.className = 'pf-pane';
        container.appendChild(pane);
        svg = el('svg',{viewBox:'0 0 1000 1000',role:'img','aria-label':mix?'两次照片按人体框叠加':recordName(r)},pane);
      }
      const label = document.createElement('span');
      label.className = 'pf-stamp' + (mix && i ? ' right' : '');
      label.style.color = color;
      label.textContent = (isBase ? '基准 ' : '对照 ') + recordName(r);
      svg.parentNode.appendChild(label);
      const group = drawSnapshot(svg,r,details[i],mix,color);
      if (mix && i) {
        group.id = 'pf-top';
        group.style.opacity = $('#pf-opacity').value / 100;
      }
    });
    if (!base) {
      const msg = document.createElement('div');
      msg.className = 'pf-help';
      msg.textContent = '还没有更早的同姿势、视角、镜像状态和模型版本记录。可在分析页复测后存入同一档案。';
      container.appendChild(msg);
    }
  } catch (e) { if (ticket === photoRequest) container.textContent = e.message; }
}

function renderMetrics() {
  const group = series(records,current);
  const all = new Map();
  for (const r of [current,base].filter(Boolean)) for (const m of r.measures) if (!all.has(m.measure)) all.set(m.measure,m);
  const table = $('#pf-table');
  const value = (r,key) => {
    const m = r?.measures.find(x => x.measure === key);
    if (!m) return '—';
    const meaning = [m.direction,m.reason || m.verdict].filter(Boolean).join(' · ');
    return esc(m.text || '—') + (meaning ? '<small>'+esc(meaning)+'</small>' : '');
  };
  table.innerHTML = '<table><thead><tr><th>指标</th><th>基准</th><th>对照</th><th>读数差</th></tr></thead><tbody></tbody></table>';
  const tbody = table.querySelector('tbody');
  for (const [key,m] of all) {
    const tr = document.createElement('tr');
    const diff = change(base,current,key);
    tr.classList.toggle('selected',key===metric);
    tr.innerHTML = `<td><button type="button" ${m.unit ? '' : 'disabled'}>${esc(m.name)}</button></td>
      <td>${value(base,key)}</td><td>${value(current,key)}</td><td>${esc(formatChange(diff,m.unit))}</td>`;
    tr.querySelector('button').onclick = () => {
      metric = key;
      $('#pf-metric').value = key;
      renderMetrics();
      $('#pf-chart').scrollIntoView({block:'nearest'});
    };
    tbody.appendChild(tr);
  }
  const ref = reading(current,metric) || group.map(r => reading(r,metric)).find(Boolean);
  const values = group.map(r => {
    const m = reading(r,metric);
    return sameUnit(ref,m) ? m : null;
  });
  const nums = values.filter(Boolean).map(m => m.value);
  $('#pf-total').textContent = nums.length + ' 次有效读数';
  const chart = $('#pf-chart');
  if (nums.length < 2) {
    chart.textContent = '至少需要两次可比的有效读数才能绘制趋势。';
    return;
  }
  chart.replaceChildren();
  const width = Math.max(640, group.length*76 + 100);
  const svg = el('svg',{viewBox:`0 0 ${width} 176`, role:'img','aria-label':ref.name+'变化趋势'},chart);
  svg.style.minWidth = width+'px';
  const lo = Math.min(...nums), hi = Math.max(...nums);
  const x = i => 64 + i * (width-116)/(group.length-1);
  const y = v => hi===lo ? 77 : 26+(hi-v)/(hi-lo)*102;
  const label = (a,b,v,anchor='middle') => { el('text',{x:a,y:b,'text-anchor':anchor},svg).textContent = v; };
  for (const tick of new Set([lo,hi])) {
    el('line',{x1:54,x2:width-30,y1:y(tick),y2:y(tick),stroke:'#303949','stroke-dasharray':'3 4'},svg);
    label(49,y(tick)+4,tick+ref.unit,'end');
  }
  group.forEach((r,i) => {
    const m=values[i], previous=values[i-1];
    label(x(i),158,r.date.slice(5)+' #'+(records.indexOf(r)+1));
    if (!m) { label(x(i),80,'—'); return; }
    if (previous) el('line',{x1:x(i-1),x2:x(i),y1:y(previous.value),y2:y(m.value),stroke:'#31b9a3','stroke-width':2},svg);
    const color = r===base ? '#78aefb' : r===current ? '#45dec0' : '#adbacb';
    const mark = el('circle',{cx:x(i),cy:y(m.value),r:r===base||r===current?5:3,fill:color},svg);
    el('title',{},mark).textContent = r.date+' · '+m.text+' '+(m.direction||'');
    label(x(i),y(m.value)-10,m.value+ref.unit);
  });
  chart.scrollLeft = Math.max(0,x(group.indexOf(current))-chart.clientWidth*.75);
}

function toggleRow(id, active) {
  const row = $('#pf-'+id);
  row.hidden = !active;
  row.querySelector('input,textarea,select').disabled = !active;
}

function fields() {
  const savingPhoto = mode === 'save';
  const creating = mode === 'new' || (savingPhoto && !$('#pf-target').value);
  toggleRow('choose', savingPhoto);
  toggleRow('name-row', creating || mode === 'person');
  toggleRow('goal-row', creating || mode === 'person');
  toggleRow('date-row', savingPhoto || mode === 'record');
  toggleRow('note-row', savingPhoto || mode === 'record');
}

async function editor(action) {
  if (saving || dialog.open) return;
  const snapshot = action === 'save' ? selectedView() : null;
  if (action === 'save' && !snapshot?.ready) return;
  if (action === 'save' || action === 'new') {
    try { await getPeople(); } catch (e) { toast(e.message,true); return; }
  }
  if (dialog.open) return;
  mode = action;
  pending = {profile:profile?.id, record:current?.id, owner:snapshot?.owner, photo:snapshot?.photo};
  form.reset();
  $('#pf-target').replaceChildren(...people.map(p => option(p.name,p.id)),option('＋ 新建档案',''));
  if (profile && people.some(p => p.id === profile.id)) $('#pf-target').value = profile.id;
  $('#pf-title').textContent = {new:'新建个人档案',person:'编辑档案',save:'存入档案',record:'编辑记录'}[mode];
  $('#pf-subtitle').textContent = snapshot
    ? snapshot.file+' · '+sceneName(snapshot.scene)+'。照片副本和测量数据仅保存在本机。'
    : mode === 'record' ? profile.name+' · '+sceneName(current.scene) : '使用昵称即可。档案只保存在本机。';
  $('#pf-error').textContent = '';
  $('#pf-delete').hidden = !['person','record'].includes(mode);
  $('#pf-name').value = mode==='person' ? profile.name : '';
  $('#pf-goal-input').value = mode==='person' ? profile.goal : '';
  $('#pf-date').max = today;
  $('#pf-date').value = mode==='record' ? current.date : today;
  $('#pf-note').value = mode==='record' ? current.note : '';
  fields();
  dialog.showModal();
}

async function submit(remove) {
  if (saving) return;
  if (remove) {
    const msg = mode === 'person'
      ? '删除“'+profile.name+'”和其中全部 '+records.length+' 条测量记录及留档照片？此操作无法撤销。'
      : '从档案中删除这次测量和留档照片？此操作无法撤销。';
    if (!window.confirm(msg)) return;
  }
  saving = true;
  $('#pf-error').textContent = '';
  const data = {date:$('#pf-date').value,note:$('#pf-note').value};
  const info = {name:$('#pf-name').value,goal:$('#pf-goal-input').value};
  let id = mode === 'save' ? $('#pf-target').value : pending.profile;
  let selection = pending.record;
  let message = remove ? '已删除' : '已保存';
  for (const b of form.elements) b.disabled = true;
  try {
    if (mode==='new') {
      const person = await api(root,{method:'POST',body:info});
      id = person.id;
      selection = null;
    }
    if (mode==='person') {
      await api(root+'/'+id,remove ? {method:'DELETE'} : {method:'PUT',body:info});
      if (remove) id = null;
    } else if (mode==='record') {
      await api(recordPath(id,pending.record),remove ? {method:'DELETE'} : {method:'PUT',body:data});
      if (remove) selection = null;
    } else if (mode==='save') {
      const body = {...data,owner:pending.owner,photo:pending.photo};
      if (!id) Object.assign(body,info);
      const result = await api(recordPath(id || 'new'),{method:'POST',body});
      id = result.profile;
      selection = result.id;
      message = result.duplicate ? '这次测量已存过，已打开原记录' : '已存入个人档案';
    }
    dialog.close();
    if (mode==='save') show('profiles');
    await openProfiles(id,selection);
    toast(message);
  } catch (e) { $('#pf-error').textContent = e.message; }
  finally {
    saving = false;
    for (const b of form.elements) b.disabled = false;
    fields();
  }
}

$('#pf-save').onclick = () => editor('save');
$('#pf-new').onclick = () => editor('new');
$('#pf-edit').onclick = () => editor('person');
$('#pf-target').onchange = fields;
$('#pf-person').onchange = e => openProfiles(e.target.value);
$('#pf-base').onchange = e => { base = records.find(r => r.id===e.target.value); render(); };
$('#pf-current').onchange = e => selectRecord(e.target.value);
$('#pf-metric').onchange = e => { metric = e.target.value; renderMetrics(); };
$('#pf-bones').onchange = $('#pf-mix').onchange = renderPhotos;
$('#pf-opacity').oninput = e => { if ($('#pf-top')) $('#pf-top').style.opacity = e.target.value/100; };
$('#pf-retest').onclick = () => {
  show('analyse');
  if (state.busy || state.measuring) return;
  if (current && profile) $('#posture').value = current.scene.posture;
  state.selected = [];
  state.run = null;
  setStage(null);
  clearReport();
  resetTimeline('选择同一视角的复拍照片，再开始测量。');
  renderStrip();
  toast('选择本次复拍照片，测量后点击“存入档案”。');
};
$('#pf-cancel').onclick = () => dialog.close();
$('#pf-delete').onclick = () => submit(true);
dialog.oncancel = event => { if (saving) event.preventDefault(); };
form.onsubmit = event => { event.preventDefault(); submit(false); };
$('.tab[data-view="profiles"]').addEventListener('click', () => openProfiles());
window.addEventListener('posture-view-changed',syncSave);
syncSave();
