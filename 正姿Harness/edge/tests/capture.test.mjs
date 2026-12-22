import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {inspect, Steady, rollDegrees, imageQuality} from '../../posture_harness/desktop/static/capture/guide.mjs';
import {cropTransform, imageTensor, dark, fuseFlip, decode, measurements} from '../../posture_harness/desktop/static/capture/geometry.mjs';

function subject() {
  const people = Array.from({length:33}, () => ({x:0.5, y:0.18, visibility:1}));
  for (const [start,y] of [[11,.31],[13,.45],[15,.55],[23,.57],[25,.71],[27,.87],[29,.89],[31,.91]]) {
    people[start] = {x:.6,y,visibility:1};
    people[start+1] = {x:.4,y,visibility:1};
  }
  return people;
}
const check = p => inspect([p],720,960,'front');
test('single-person framing and view direction', () => {
  assert.equal(check(subject()).ok,true);
  assert.equal(inspect([],720,960,'front').ok,false);
  assert.equal(inspect([subject(),subject()],720,960,'front').ok,false);
  assert.equal(inspect([subject()],720,960,'back').ok,false);
  assert.equal(inspect([subject()],720,960,'side').ok,false);
  const side=subject();
  side[11].x=.51; side[12].x=.49; side[28].visibility=0;
  assert.equal(inspect([side],720,960,'side').ok,true);
  const back = subject().map(p => ({...p,x:1-p.x}));
  assert.equal(inspect([back],720,960,'back').ok,true);
});
test('ankle, toe, head, cropping and framing failures', () => {
  for (const index of [25,27,32]) {
    const p=subject(); p[index].visibility=.1;
    assert.equal(check(p).ok,false);
  }
  const p=subject();
  p[0].y=.04;
  assert.equal(check(p).ok,false);
  assert.equal(check(subject().map(p => ({...p,x:p.x+.19}))).ok,false);
  assert.equal(check(subject().map(p => ({...p,y:p.y*.45+.2}))).ok,false);
  p[0].y=.18; p[31].y=.99;
  assert.equal(check(p).ok,false);
});
test('stability requires enough good frames, no drift or long gap, picks best', () => {
  const s=new Steady();
  for (let i=0;i<9;i++) {
    const state=s.update(i*200,[.5,.3],i===4 ? 10 : 2);
    assert.equal(state.ready,false);
    assert.equal(state.better,i===0 || i===4);
  }
  assert.equal(s.update(1800,[.5,.3],2).ready,true);
  assert.equal(s.update(2000,[.55,.3],1).progress,0);
  assert.equal(s.update(3000,[.55,.3],1).progress,0);
  s.reset();
  assert.equal(s.update(3200,[.55,.3],1).better,true);
});
test('gravity ignores unavailable and flat data, supports portrait and landscape', () => {
  assert.equal(rollDegrees(null,9.8),null);
  assert.equal(rollDegrees(.1,.2),null);
  assert.equal(rollDegrees(0,-9.8),0);
  assert.equal(rollDegrees(9.8,0,90),0);
  assert.ok(Math.abs(rollDegrees(1,9.8))>5);
});
test('quality rejects dark, overexposed and flat images', () => {
  const frame=new Uint8ClampedArray(64*64*4);
  for (const v of [0,255,129]) assert.equal(imageQuality(frame.fill(v),64,64).ok,false);
  for (let i=0;i<64*64;i+=2) frame.fill(190,i*4,i*4+4);
  assert.equal(imageQuality(frame,64,64).ok,true);
});
test('letterboxing, colour normalisation, spatial flip and channel exchange', () => {
  const t=cropTransform([40,80,140,300],[384,288],1.25);
  assert.equal(110*t.sx+t.tx,143.5);
  assert.equal(230*t.sy+t.ty,191.5);
  const a=imageTensor([255,0,0,255,0,0,255,255],2,1,true);
  assert.ok(a[0]<0 && a[1]>0 && a[4]>0 && a[5]<0);
  const h=new Float32Array(4);
  fuseFlip(h,[2,4,6,8],[1,0],2,1);
  assert.deepEqual([...h],[4,3,2,1]);
});
test('DARK recovers subpixel coordinates and leaves borders bounded', () => {
  const w=72,h=96,x=31.37,y=62.65;
  const heat=Float32Array.from({length:w*h},(_,i) =>
    Math.exp(-((i%w-x)**2+(Math.floor(i/w)-y)**2)/8));
  const result=dark(heat,w,h,2);
  assert.ok(Math.hypot(result.x-x,result.y-y)<.01);
  const meta={input_hw:[384,288],heatmap_hw:[h,w],sigma:2,points:[{id:'C0'}]};
  const t=cropTransform([0,0,288,384],meta.input_hw,1);
  const [p]=decode(heat,meta,t);
  assert.ok(Math.abs(p.x-x*288/71)<.05);
  heat.fill(0); heat[0]=1;
  assert.equal(dark(heat,w,h,2).x,0);
  heat[15]=NaN;
  assert.throws(()=>decode(heat,meta,t));
});
test('line, joint, offset, mirror, bend, chain and missing measurements', () => {
  const points=[[0,0],[10,0],[10,10],[5,0],[5,5]].map(([x,y])=>({x,y}));
  const specs=[
    ['line',[0,1]],['joint',[0,1,2]],['offset',[3,0,0,1,0,1]],
    ['mirror',[3,0,1,0,1]],['bend',[0,3,1]],['midline_max',[0,4,1]],['ratio',[0,1,2,2]],
    ['normal',[4,0,1]],['balance',[0,3,1]],['pair',[0,1,1,2]],['normal_diff',[4,3,1,0,0,1]],
    ['relline',[0,1,0,1]],['midline_mean',[0,4,1]],['vector',[1,2]]
  ];
  const measures=specs.map(([kind,ix])=>({name:kind,kind,ids:ix.map(i=>[i]),
    segments:kind==='ratio'?[[2,3]]:[],unit:['line','joint','pair','relline','vector'].includes(kind)?'deg':'ratio'}));
  measures.push({kind:'chain_diff',ids:[[[0],[3],[1]],[[1],[2]]],segments:[]});
  const rows=measurements(points,{measures,minimum_fraction:.01},[0,0,40,40]);
  assert.deepEqual(rows.map(r=>r.value),[0,90,.5,0,0,.5,null,.5,0,90,.5,0,.5,90,0]);
  assert.ok(rows.every(r=>r.halfwidth95===null));
});
test('page has all controls used by the camera module', async () => {
  const root=new URL('../../posture_harness/desktop/static/capture/',import.meta.url);
  const html=await readFile(new URL('index.html',root),'utf8');
  const module=await readFile(new URL('capture.mjs',root),'utf8');
  for (const [,id] of module.matchAll(/\$\('([^']+)'\)/g)) assert.ok(html.includes('id="'+id+'"'),id);
});

// Exercise both site build modes in an isolated tree. Fixtures contain only text.
test('packaging isolates the site, verifies the graph and retains a prior build', async t => {
  const {mkdir, mkdtemp, copyFile, rm, writeFile, readdir} = await import('node:fs/promises');
  const {join} = await import('node:path');
  const {tmpdir} = await import('node:os');
  const {createHash} = await import('node:crypto');
  const {spawnSync} = await import('node:child_process');
  const root=await mkdtemp(join(tmpdir(),'zz-capture-'));
  t.after(()=>rm(root,{recursive:true,force:true}));
  const edge=join(root,'edge'), source=join(root,'posture_harness/desktop/static/capture');
  const modules=join(edge,'node_modules');
  const vision=join(modules,'@mediapipe/tasks-vision'), runtime=join(modules,'onnxruntime-web/dist');
  const model=join(edge,'work/model'), site=join(edge,'work/site');
  for (const folder of [source,join(vision,'wasm'),runtime,model]) await mkdir(folder,{recursive:true});
  await copyFile(new URL('../prepare.mjs',import.meta.url),join(edge,'prepare.mjs'));
  for (const file of ['index.html','capture.css','capture.mjs','geometry.mjs','guide.mjs','inference.mjs','not-public.txt']) {
    await writeFile(join(source,file),'fixture');
  }
  await writeFile(join(vision,'vision_bundle.mjs'),'fixture');
  await writeFile(join(vision,'wasm/vision_wasm_internal.wasm'),'fixture');
  for (const file of ['ort.wasm.min.mjs','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm']) {
    await writeFile(join(runtime,file),'fixture');
  }
  const task=join(root,'mock.task');
  await writeFile(task,'fixture');
  const graph='flash-'+createHash('sha256').update('sample').digest('hex')+'.onnx';
  const build=(...args)=>spawnSync(process.execPath,['prepare.mjs',...args],
    {cwd:edge,encoding:'utf8',env:{...process.env,POSTURE_POSE_TASK:task}});
  let result=build();
  assert.equal(result.status,0,result.stderr);
  assert.ok(!(await readdir(site)).includes('not-public.txt'));
  assert.ok(!(await readdir(join(site,'vendor'))).includes('flash.json'));
  await writeFile(join(model,'flash.json'),JSON.stringify({file:graph}));
  await writeFile(join(model,'NOTICE.md'),'fixture');
  await writeFile(join(model,graph),'sample');
  result=build('--flash');
  assert.equal(result.status,0,result.stderr);
  await writeFile(join(model,graph),'invalid');
  assert.notEqual(build('--flash').status,0);
  assert.equal(build().status,0);
  for (const d of [source,site]) assert.equal(await readFile(join(d,'vendor',graph),'utf8'),'sample');
});
