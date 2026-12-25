import test from 'node:test';
import assert from 'node:assert/strict';
import {series, change, reading, formatChange} from '../posture_harness/desktop/static/trend.mjs';

const first = {id:'a',scene:{posture:'standing',view:'front',mirrored:false},model:'v1',version:'1',
  flags:{},measures:[{measure:'head',unit:'%',value:4.13,percent_of:'躯干长度'}]};
const last = {...first,id:'b',measures:[{...first.measures[0],value:2.2}]};
test('displayed differences and percentage points', () => {
  assert.equal(change(first,last,'head'),-1.93);
  assert.equal(formatChange(-1.93,'%'),'-1.93 个百分点');
  assert.equal(change(first,first,'head'),null);
  assert.equal(formatChange(null,'°'),'—');
});
test('incompatible views, mirror, posture and model are isolated', () => {
  for (const other of [{posture:'sitting'},{view:'back'},{view:'side'},{mirrored:null},{mirrored:true}]) {
    const modified = {...first,scene:{...first.scene,...other}};
    assert.deepEqual(series([modified,last],last),[last]);
  }
  assert.equal(change(first,{...last,model:'v2'},'head'),null);
  const scene={...first.scene,view:'side',facing:'image_left'};
  assert.equal(change({...first,scene},{...last,scene:{...scene,facing:'image_right'}},'head'),null);
});
test('missing values, unusable geometry and conflicts leave gaps', () => {
  for (const flag of ['lost','conflict','separate']) assert.equal(reading({...first,flags:{head:flag}},'head'),null);
  for (const field of [{value:null},{blocked:true},{status:'unusable'},{unit:'°'},{percent_of:'肩宽'}]) {
    assert.equal(change(first,{...last,measures:[{...last.measures[0],...field}]},'head'),null);
  }
  assert.equal(reading(first,'unavailable'),null);
  assert.equal(reading({...first,flags:{head:'uncertain'}},'head').value,4.13);
});
