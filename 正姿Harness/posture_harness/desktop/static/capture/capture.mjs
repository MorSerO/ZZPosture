import { inspect, imageQuality, rollDegrees, Steady } from './guide.mjs';

const $ = id => document.getElementById(id);
const video = $('video'), still = $('still'), progress = $('progress');
const embedded = window.parent !== window && location.search === '?desktop';
const view = () => document.querySelector('[name=view]:checked').value;
const steady = new Steady();
const sample = document.createElement('canvas');
const pixels = sample.getContext('2d', {willReadFrequently:true});
let generation = 0, timer, stream, detector, best, shot, worker;
let facing = 'user', roll = null, gravityTime = 0;
const hint = message => { $('guide').textContent = message; };
const info = message => { $('info').textContent = message; };

function reset() {
  steady.reset();
  best = null;
  progress.value = 0;
  $('box').hidden = true;
}

function stop() {
  generation++;
  clearTimeout(timer);
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  if (detector) detector.close();
  detector = null;
  window.removeEventListener('devicemotion', gravity);
  roll = null;
  $('level-ok').checked = false;
  $('manual').hidden = false;
  $('level').textContent = '请手动核对网格';
  video.hidden = $('grid').hidden = $('live').hidden = $('switch').hidden = true;
  $('snap').disabled = true;
  $('empty').hidden = $('start').hidden = false;
  $('start').disabled = false;
  reset();
}

function cleanupShot() {
  if (worker) worker.terminate();
  worker = null;
  shot = null;
  for (const id of ['save', 'download']) {
    if ($(id).hasAttribute('href')) URL.revokeObjectURL($(id).href);
    $(id).removeAttribute('href');
  }
  still.width = still.height = 1;
  still.hidden = $('after').hidden = $('download').hidden = true;
  $('empty').hidden = $('before').hidden = false;
  $('result').textContent = '';
  $('use').disabled = $('locate').disabled = false;
}

function gravity(event) {
  const g = event.accelerationIncludingGravity;
  if (!g) return;
  roll = rollDegrees(g.x, g.y, screen.orientation?.angle ?? window.orientation ?? 0);
  gravityTime = performance.now();
}

async function listenForLevel(id) {
  try {
    const motion = window.DeviceMotionEvent;
    if (!motion) return;
    if (motion.requestPermission && await motion.requestPermission() !== 'granted') return;
    if (id === generation) window.addEventListener('devicemotion', gravity);
  } catch { /* Manual grid stays available. */ }
}

function levelOK() {
  const available = roll !== null && performance.now() - gravityTime < 1200;
  $('manual').hidden = available;
  $('level').textContent = available ? '设备横倾约 ' + Math.abs(roll).toFixed(1) + '°' : '未获得水平传感器数据，请手动核对网格';
  return available ? Math.abs(roll) <= 2 : $('level-ok').checked;
}

async function makeDetector(mode) {
  const {FilesetResolver, PoseLandmarker} = await import('./vendor/vision_bundle.mjs');
  const files = await FilesetResolver.forVisionTasks(new URL('./vendor/wasm', import.meta.url).href);
  return PoseLandmarker.createFromOptions(files, {
    baseOptions: {modelAssetPath: new URL('./vendor/pose_landmarker_lite.task', import.meta.url).href, delegate:'CPU'},
    runningMode: mode, numPoses: 2, minPoseDetectionConfidence: 0.55, minPosePresenceConfidence: 0.55
  });
}

function freeze(source, box = null) {
  const canvas = document.createElement('canvas');
  canvas.width = source.videoWidth || source.naturalWidth || source.width;
  canvas.height = source.videoHeight || source.naturalHeight || source.height;
  canvas.getContext('2d').drawImage(source, 0, 0);
  return {canvas, box};
}

function review(frame, message) {
  stop();
  const id = generation;
  shot = frame;
  $('empty').hidden = $('before').hidden = true;
  $('after').hidden = still.hidden = false;
  $('use').hidden = !embedded;
  still.width = frame.canvas.width;
  still.height = frame.canvas.height;
  still.getContext('2d').drawImage(frame.canvas, 0, 0);
  $('save').hidden = true;
  frame.canvas.toBlob(blob => {
    if (!blob || id !== generation) return;
    $('save').href = URL.createObjectURL(blob);
    $('save').hidden = false;
  }, 'image/jpeg', 0.97);
  info('请确认全身入镜、画面清晰。' + (embedded ? '确认加入后才会保存到本机照片库。' : '保存照片后可在桌面端生成完整报告。'));
  hint(message);
}

function examine(now) {
  const {videoWidth:w, videoHeight:h} = video;
  const frame = inspect(detector.detectForVideo(video, now).landmarks, w, h, view());
  const level = levelOK();
  if (!frame.ok) { reset(); hint(frame.message); return; }
  const [x,y,width,height] = frame.box;
  const box = [x*w, y*h, width*w, height*h];
  sample.width = 96;
  sample.height = 192;
  pixels.drawImage(video, ...box, 0, 0, 96, 192);
  const quality = imageQuality(pixels.getImageData(0,0,96,192).data, 96, 192);
  if (!level || !quality.ok) {
    reset();
    hint(!level ? '请将设备放平，核对网格' : quality.message);
    return;
  }
  const rect = $('box');
  Object.assign(rect.style, {left:x*100+'%',top:y*100+'%',width:width*100+'%',height:height*100+'%'});
  rect.hidden = false;
  if (!$('auto').checked) { hint('构图合适，可以拍照'); return; }
  const decision = steady.update(now, frame.anchor, quality.score);
  if (decision.better) best = freeze(video, box);
  progress.value = decision.progress;
  hint('保持自然站立，正在选取清晰帧');
  if (decision.ready) review(best, '已选取稳定时段的清晰帧');
}

async function start() {
  stop();
  const id = generation;
  info('');
  if (!navigator.mediaDevices?.getUserMedia) {
    hint('请使用 HTTPS 或本机地址打开，并允许相机访问');
    return;
  }
  $('start').disabled = true;
  $('live').hidden = false;
  hint('正在连接相机…');
  listenForLevel(id);
  try {
    const camera = await navigator.mediaDevices.getUserMedia({audio:false, video:{
      facingMode:{ideal:facing}, width:{ideal:1920}, height:{ideal:1080}
    }});
    if (id !== generation) { camera.getTracks().forEach(track => track.stop()); return; }
    video.srcObject = stream = camera;
    camera.getVideoTracks()[0].onended = () => {
      if (id === generation) { stop(); hint('相机已断开，请重新打开'); }
    };
    await video.play();
    if (id !== generation) return;
    $('empty').hidden = $('start').hidden = true;
    video.hidden = $('grid').hidden = $('live').hidden = $('switch').hidden = false;
    $('snap').disabled = false;
  } catch (e) {
    if (id !== generation) return;
    stop();
    hint(e.name === 'NotAllowedError' ? '相机权限被拒绝，请授权或选择照片' : '无法连接相机，请检查设备是否被占用');
    return;
  }
  hint('正在加载取景模型，可先手动拍照');
  try {
    const model = await makeDetector('VIDEO');
    if (id !== generation) { model.close(); return; }
    detector = model;
  } catch {
    if (id === generation) {
      hint('手动取景 · 请核对网格和头脚留白');
      info('未加载取景资源，自动拍照已暂停。请按部署说明准备资源。');
    }
    return;
  }
  let lastTime = -1;
  function tick() {
    if (id !== generation) return;
    if (video.readyState >= 2 && video.currentTime !== lastTime) {
      lastTime = video.currentTime;
      try { examine(performance.now()); }
      catch { reset(); hint('自动检查中断，可手动拍照或重开相机'); return; }
    }
    if (id === generation) timer = setTimeout(tick, 140);
  }
  tick();
}

function leave() {
  stop();
  cleanupShot();
  info('');
  hint('请留出头顶和脚下的空间');
}
$('start').onclick = start;
$('switch').onclick = () => { facing = facing === 'user' ? 'environment' : 'user'; start(); };
$('stop').onclick = $('again').onclick = leave;
$('snap').onclick = () => {
  if (video.readyState >= 2) review(freeze(video), '手动拍摄 · 请确认构图');
};
$('auto').onchange = reset;
$('level-ok').onchange = reset;
window.addEventListener('orientationchange', () => {
  roll = null;
  $('level-ok').checked = false;
  reset();
});
function updateView() {
  reset();
  $('pose').textContent = {front:'面对镜头，双手自然下垂，双脚完整入镜。',side:'身体转到正侧面，露出近侧的耳、肩、膝和脚。',back:'背对镜头，双脚完整入镜，头部自然朝前。'}[view()];
}
document.querySelectorAll('[name=view]').forEach(input => input.onchange = updateView);
updateView();
$('file').onchange = async event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file) return;
  leave();
  const id = generation;
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    if (id !== generation) return;
    if (img.naturalWidth * img.naturalHeight > 24000000) throw Error();
    review(freeze(img), '已选择照片');
  } catch { if (id === generation) hint('图片过大或无法解码，请选用 2400 万像素以内的照片'); }
  finally { URL.revokeObjectURL(url); }
};

$('close').hidden = !embedded;
$('close').onclick = () => { leave(); parent.postMessage({type:'capture-close'}, location.origin); };
$('use').onclick = () => {
  const frame = shot;
  $('use').disabled = true;
  frame.canvas.toBlob(blob => {
    if (!blob || !blob.size || blob.size > 40 * 1024 * 1024) {
      $('use').disabled = false;
      info('图片过大或编码失败，请保存照片后再添加。');
    } else if (frame === shot) parent.postMessage({type:'capture-use', blob}, location.origin);
  }, 'image/png');
};
window.addEventListener('message', e => {
  if (embedded && e.origin === location.origin && e.source === parent && e.data?.type === 'capture-error') {
    $('use').disabled = false;
    info(e.data.message);
  }
});
window.addEventListener('pagehide', leave);
document.addEventListener('visibilitychange', () => {
  if (document.hidden && !shot) { stop(); hint('页面已隐藏，相机已关闭'); }
});

$('locate').onclick = async () => {
  const frame = shot;
  const id = generation;
  if (!frame || worker) return;
  $('locate').disabled = true;
  $('download').hidden = true;
  $('result').textContent = '准备本机定位…';
  try {
    const manifest = await fetch('./vendor/flash.json', {cache:'no-store'});
    if (id !== generation) return;
    if (!manifest.ok) {
      $('result').textContent = '当前仅部署了取景页。端侧定位需要导出 Flash 并执行 npm run build。';
      $('locate').disabled = false;
      return;
    }
    if (!frame.box) {
      const model = await makeDetector('IMAGE');
      try {
        if (generation !== id) return;
        const {canvas} = frame;
        const people = model.detect(canvas).landmarks;
        const guide = inspect(people, canvas.width, canvas.height, view());
        if (!guide.ok) throw new Error(guide.message);
        frame.box = guide.box.map((n,i) => n * (i % 2 ? canvas.height : canvas.width));
      } finally { model.close(); }
    }
    const bitmap = await createImageBitmap(frame.canvas);
    if (id !== generation) { bitmap.close(); return; }
    worker = new Worker(new URL('./inference.mjs', import.meta.url), {type:'module'});
    const activeJob = worker;
    const finish = message => {
      if (id !== generation || worker !== activeJob) return;
      worker.terminate();
      worker = null;
      $('locate').disabled = false;
      $('result').textContent = message;
    };
    worker.onerror = () => finish('浏览器无法启动推理线程，请检查部署文件和设备内存。');
    worker.onmessage = ({data}) => {
      if (id !== generation || worker !== activeJob) return;
      if (data.error) { finish(data.error); return; }
      const ctx = still.getContext('2d');
      ctx.drawImage(frame.canvas, 0, 0);
      for (const point of data.points) {
        ctx.beginPath();
        ctx.fillStyle = point.index < 23 ? '#36f4c2' : point.index < 61 ? '#ffbf60' : '#79acff';
        ctx.arc(point.x, point.y, Math.max(2, still.height / 380), 0, Math.PI * 2);
        ctx.fill();
      }
      if ($('download').hasAttribute('href')) URL.revokeObjectURL($('download').href);
      $('download').href = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)], {type:'application/json'}));
      $('download').hidden = false;
      finish('已定位 69 点，耗时 ' + data.elapsed_ms + ' ms。JSON 含 37 项图像几何量，未校准，仅供开发核对。');
    };
    worker.postMessage({bitmap, box:frame.box, flip:$('flip').checked}, [bitmap]);
  } catch (e) {
    if (generation === id) {
      worker?.terminate();
      worker = null;
      $('locate').disabled = false;
      $('result').textContent = '定位未完成。请检查取景资源和拍摄角度。' + e.message;
    }
  }
};
