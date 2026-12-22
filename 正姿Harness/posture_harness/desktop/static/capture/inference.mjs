import {cropTransform, imageTensor, fuseFlip, decode, measurements} from './geometry.mjs';

async function loadMeta() {
  const response = await fetch('./vendor/flash.json', {cache:'no-store'});
  if (!response.ok) throw Error('还未部署端侧模型，请先按文档导出并打包。');
  const meta = await response.json();
  if (meta.version !== 1 || !/^flash-[a-f0-9]{64}\.onnx$/.test(meta.file)
      || meta.points.length !== 69 || meta.measures.length !== 37) throw Error('端侧资源版本不匹配');
  return meta;
}

async function run({bitmap, box, flip}) {
  const start = performance.now();
  const meta = await loadMeta();
  const [ih,iw] = meta.input_hw, [h,w] = meta.heatmap_hw;
  const transform = cropTransform(box,meta.input_hw,meta.padding);
  const canvas = new OffscreenCanvas(iw,ih);
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#000';
  ctx.fillRect(0,0,iw,ih);
  ctx.setTransform(transform.sx,0,0,transform.sy,transform.tx,transform.ty);
  ctx.drawImage(bitmap,0,0);
  const image_hw = [bitmap.height,bitmap.width];
  bitmap.close();
  const pixels = ctx.getImageData(0,0,iw,ih).data;
  const ort = await import('./vendor/ort.wasm.min.mjs');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('./vendor/',import.meta.url).href;
  const session = await ort.InferenceSession.create(new URL('./vendor/'+meta.file,import.meta.url).href,
    {executionProviders:['wasm'], graphOptimizationLevel:'all'});
  async function forward(mirror) {
    const input = new ort.Tensor('float32',imageTensor(pixels,iw,ih,mirror),[1,3,ih,iw]);
    const output = await session.run({image:input});
    return output.heatmaps.data;
  }
  try {
    const heat = await forward(false);
    if (flip) fuseFlip(heat, await forward(true), meta.flip_indices,w,h);
    const points = decode(heat,meta,transform);
    return {version:meta.version,model:meta.file,precision:meta.precision,flip,image_hw,box_xywh:box,
      calibrated:false,points,measures:measurements(points,meta,box),elapsed_ms:Math.round(performance.now()-start)};
  } finally { await session.release(); }
}

self.onmessage = async ({data}) => {
  try { self.postMessage(await run(data)); }
  catch (error) { self.postMessage({error:'端侧定位失败。' + error.message}); }
};
