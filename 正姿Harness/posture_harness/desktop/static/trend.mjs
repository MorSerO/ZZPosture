// Reuse the readings and display units supplied by the desktop. No grading here.
export function seriesKey(record) {
  const s = record.scene;
  return JSON.stringify([s.posture, s.view, s.view === 'side' ? s.facing : null, s.mirrored,
    record.model, record.version]);
}

export function comparable(a, b) {
  if (!a || !b || a.id === b.id) return false;
  const s = a.scene;
  if (!s.posture || !s.view || s.mirrored == null) return false;
  if (s.view === 'side' && !['image_left','image_right'].includes(s.facing)) return false;
  return seriesKey(a) === seriesKey(b);
}

export function series(records, current) {
  return records.filter(record => record.id === current.id || comparable(record, current));
}

export function reading(record, key) {
  const m = record?.measures.find(item => item.measure === key);
  if (!m || !Number.isFinite(m.value) || m.blocked || ['unusable','not_applicable'].includes(m.status)) return null;
  if (['conflict','lost','separate'].includes(record.flags[key])) return null;
  return m;
}

export function sameUnit(a, b) {
  return a && b && a.unit === b.unit && a.percent_of === b.percent_of;
}

export function change(earlier, later, key) {
  if (!comparable(earlier, later)) return null;
  const first = reading(earlier, key);
  const last = reading(later, key);
  if (!sameUnit(first, last)) return null;
  return Number((last.value - first.value).toFixed(last.unit === '倍' ? 3 : 2));
}

export function formatChange(delta, unit) {
  if (delta == null) return '—';
  return (delta > 0 ? '+' : '') + delta + (unit === '%' ? ' 个百分点' : unit);
}
