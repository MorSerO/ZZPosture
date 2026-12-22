// Run explicitly after installing the two pinned packages. No code runs on install.
import {createHash} from 'node:crypto';
import {createReadStream} from 'node:fs';
import {access, copyFile, cp, mkdir, mkdtemp, readFile, rename, rm, writeFile} from 'node:fs/promises';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const src = resolve(here, '../posture_harness/desktop/static/capture');
const packages = join(here, 'node_modules');
const work = join(here, 'work');
const includeFlash = process.argv.includes('--flash');
const assetURL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const task = 'pose_landmarker_lite.task';

async function exists(file) {
  try { await access(file); return true; }
  catch (e) { if (e.code === 'ENOENT') return false; throw e; }
}

async function checksum(file) {
  const hash = createHash('sha256');
  for await (const data of createReadStream(file)) hash.update(data);
  return hash.digest('hex');
}

async function prepareCamera(vendor) {
  const pkg = join(packages, '@mediapipe/tasks-vision');
  await mkdir(vendor, {recursive:true});
  await copyFile(join(pkg,'vision_bundle.mjs'), join(vendor,'vision_bundle.mjs'));
  await cp(join(pkg,'wasm'), join(vendor,'wasm'), {recursive:true});
  const local = process.env.POSTURE_POSE_TASK || join(work,task);
  if (!await exists(local)) {
    if (process.env.POSTURE_POSE_TASK) throw Error('找不到指定的取景模型');
    const response = await fetch(assetURL, {signal: AbortSignal.timeout(120000)});
    if (!response.ok) throw Error('取景模型下载失败 ' + response.status);
    const bytes = Buffer.from(await response.arrayBuffer());
    if (bytes.length < 1000000 || !bytes.subarray(0,8).includes('PK')) throw Error('取景模型文件格式异常');
    await writeFile(local+'.part',bytes);
    await rename(local+'.part',local);
  }
  await copyFile(local,join(vendor,task));
  console.log(task, await checksum(local));
}

async function prepareFlash(vendor) {
  const folder = join(work,'model');
  const meta = JSON.parse(await readFile(join(folder,'flash.json'),'utf8'));
  if (!/^flash-[a-f0-9]{64}\.onnx$/.test(meta.file) ||
      meta.file !== 'flash-' + await checksum(join(folder,meta.file)) + '.onnx') {
    throw Error('导出的模型与清单不一致');
  }
  const dist = join(packages,'onnxruntime-web/dist');
  for (const name of ['ort.wasm.min.mjs','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm']) {
    await copyFile(join(dist,name),join(vendor,name));
  }
  for (const name of [meta.file,'flash.json','NOTICE.md']) await copyFile(join(folder,name),join(vendor,name));
}

async function replaceFolder(staged, destination) {
  const backup = destination + '.previous';
  if (await exists(backup)) throw Error('上一次替换尚未完成，请检查 ' + backup);
  const previous = await exists(destination);
  if (previous) await rename(destination,backup);
  try { await rename(staged,destination); }
  catch (e) {
    if (previous) await rename(backup,destination);
    throw e;
  }
  if (previous) await rm(backup,{recursive:true});
}

await mkdir(work,{recursive:true});
const temp = await mkdtemp(join(work,'pack-'));
try {
  const site = join(temp,'site');
  const vendor = join(site,'vendor');
  await prepareCamera(vendor);
  const existing = join(src,'vendor');
  const alreadyBuilt = await exists(join(existing,'flash.json'));
  if (includeFlash) await prepareFlash(vendor);
  else if (alreadyBuilt) {
    // Keep an existing edge bundle when refreshing just the camera files.
    const meta = JSON.parse(await readFile(join(existing,'flash.json'),'utf8'));
    if (!/^flash-[a-f0-9]{64}\.onnx$/.test(meta.file)) throw Error('已有端侧模型清单异常');
    for (const name of [meta.file,'flash.json','NOTICE.md','ort.wasm.min.mjs','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm']) {
      await copyFile(join(existing,name),join(vendor,name));
    }
  }
  for (const file of ['index.html','capture.css','capture.mjs','geometry.mjs','guide.mjs','inference.mjs']) {
    await copyFile(join(src,file),join(site,file));
  }
  await writeFile(join(vendor,'SOURCES.txt'), [
    'MediaPipe Tasks Vision 0.10.21 | https://github.com/google-ai-edge/mediapipe | Apache-2.0',
    assetURL, 'ONNX Runtime Web 1.22.0 | https://github.com/microsoft/onnxruntime | MIT',
    'ZZPosture-Flash | https://huggingface.co/MorSerO/ZZPosture-Flash | CC BY-NC 4.0'
  ].join('\n'));
  for (const pkg of ['@mediapipe/tasks-vision','onnxruntime-web','onnxruntime-common']) {
    for (const file of ['LICENSE','LICENSE.txt','LICENSE.md','ThirdPartyNotices.txt']) {
      const path = join(packages,pkg,file);
      if (await exists(path)) await copyFile(path,join(vendor,pkg.replace('/','-')+'-'+file));
    }
  }
  const desktop = join(temp,'desktop');
  await cp(vendor,desktop,{recursive:true});
  await replaceFolder(desktop,existing);
  await replaceFolder(site,join(work,'site'));
  console.log('桌面拍摄资源已准备，独立站点位于', join(work,'site'));
} finally {
  await rm(temp,{recursive:true,force:true});
}
