// Coordinates from the preview detector are normalised to the unmirrored sensor frame.
const midpoint = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const visible = p => p && Number.isFinite(p.x) && Number.isFinite(p.y)
  && (p.visibility ?? 0) >= 0.55 && (p.presence ?? 1) >= 0.55;
const fail = message => ({ ok: false, message });

export function inspect(people, width, height, view) {
  if (!people.length) return fail('请站到画面中央，让头和脚都入镜');
  if (people.length > 1) return fail('画面里有多人，请单独入镜');
  const p = people[0];
  const pair = (a, b) => view === 'side' ? visible(p[a]) || visible(p[b]) : visible(p[a]) && visible(p[b]);
  if (![11,12,23,24].every(i => p[i] && Number.isFinite(p[i].x) && Number.isFinite(p[i].y))
      || !pair(11, 12) || !pair(23, 24)) return fail('请让肩膀和腰胯露出来');
  if (view === 'side' && ![0,1].some(i => [11,23,25,27,31].every(j => visible(p[j+i])))) {
    return fail('请让靠近镜头的一侧从肩到脚完整入镜');
  }
  const head = p.slice(0, 11).filter(visible);
  if (!head.length) return fail('头部不清楚，请检查遮挡和构图');
  if (!pair(25, 26) || !pair(27, 28) || !pair(31, 32)) return fail('请让膝盖、脚踝和脚尖完整入镜');
  const seen = p.filter(visible);
  const xs = seen.map(q => q.x), ys = seen.map(q => q.y);
  const low = Math.max(...ys);
  const high = Math.min(...ys);
  const span = low - high;
  const top = high - 0.085 * span; // head landmarks stop around the eyes
  const left = Math.min(...xs), right = Math.max(...xs);
  if (top < 0.02 || low > 0.97 || left < 0.02 || right > 0.98) return fail('请退后一点，头顶、手脚和画面边缘留出空隙');
  if (span < 0.51) return fail('请靠近一些，让全身占画面约七成');
  const shoulders = midpoint(p[11], p[12]), hips = midpoint(p[23], p[24]);
  const distance = (a, b) => Math.hypot((a.x - b.x) * width, (a.y - b.y) * height);
  const trunk = distance(shoulders, hips);
  if (trunk < height * 0.12 || hips.y <= shoulders.y) return fail('请保持自然站立');
  if (Math.abs(hips.x - 0.5) > 0.14) return fail('请向画面中央移动');
  const ratio = distance(p[11], p[12]) / trunk;
  if (view === 'side' && ratio > 0.38) return fail('请将身体转到正侧面');
  if (view !== 'side' && ratio < 0.55) return fail('请减少身体转动，让双肩完整展开在画面里');
  if (view === 'front' && p[11].x < p[12].x) return fail('请面对镜头');
  if (view === 'back' && p[11].x > p[12].x) return fail('请背对镜头');
  const box = [left, top, right - left, low - top];
  return {ok: true, box, anchor: [shoulders.x, shoulders.y, hips.x, hips.y, high, low]};
}

export function imageQuality(rgba, width, height) {
  const grey = new Float32Array(width * height);
  let sum = 0, energy = 0;
  for (let i = 0; i < grey.length; i++) {
    const j = i * 4;
    grey[i] = 0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2];
    sum += grey[i];
  }
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const lap = 4 * grey[i] - grey[i-1] - grey[i+1] - grey[i-width] - grey[i+width];
      energy += lap * lap;
    }
  }
  const brightness = sum / grey.length;
  const sharpness = energy / ((width - 2) * (height - 2));
  if (brightness < 48) return fail('画面偏暗，请增加正面光线');
  if (brightness > 221) return fail('画面过亮，请避开强光');
  if (sharpness < 28) return fail('画面偏糊，请保持镜头稳定并对焦');
  return {ok: true, score: Math.log1p(sharpness) - Math.abs(brightness - 135) / 130};
}

// Gravity projected on the screen. Ignore devices lying almost flat.
export function rollDegrees(x, y, rotation = 0) {
  if (![x, y].every(Number.isFinite) || Math.hypot(x, y) < 6) return null;
  const raw = Math.atan2(x, y) * 180 / Math.PI;
  return ((raw + rotation + 450) % 180) - 90;
}

export class Steady {
  reset() {
    this.first = null;
    this.count = 0;
    this.best = -Infinity;
  }

  update(now, anchor, score) {
    const moved = !this.first || now - this.last > 650 ||
      anchor.some((v, i) => Math.abs(v - this.first[i]) > 0.025);
    if (moved) {
      this.reset();
      this.first = anchor.slice();
      this.start = now;
    }
    this.last = now;
    this.count++;
    const better = score > this.best;
    if (better) this.best = score;
    const progress = Math.min(1, (now - this.start) / 1800, this.count / 6);
    return {better, progress, ready: progress >= 1};
  }
}
