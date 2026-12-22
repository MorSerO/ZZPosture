// Match the released Flash crop and (size - 1) pixel convention.
export function cropTransform([x,y,w,h], [height,width], padding) {
  const aspect = width / height;
  const span = Math.max(w, h * aspect) * padding;
  const sx = (width - 1) / span, sy = (height - 1) * aspect / span;
  return {sx, sy, tx:(width-1)/2 - sx*(x+w/2), ty:(height-1)/2 - sy*(y+h/2)};
}

export function imageTensor(rgba, width, height, flip) {
  const n = width * height, out = new Float32Array(3*n);
  for (let i=0; i<n; i++) {
    const src = 4 * (flip ? i + width - 1 - 2*(i % width) : i);
    out[i] = (rgba[src]/255 - 0.485)/0.229;
    out[n+i] = (rgba[src+1]/255 - 0.456)/0.224;
    out[2*n+i] = (rgba[src+2]/255 - 0.406)/0.225;
  }
  return out;
}

export function fuseFlip(heat, mirror, map, w, h) {
  for (let j=0; j<map.length; j++) {
    for (let i=0; i<w*h; i++) {
      const other = map[j]*w*h + i + w - 1 - 2*(i%w);
      const pos = j*w*h + i;
      heat[pos] = (heat[pos] + mirror[other])/2;
    }
  }
}

// DARK only needs the blurred values near the maximum. Normalising all by
// one peak factor would add a constant to the log, cancelled by differences.
export function dark(heat, w, h, sigma) {
  let index = 0;
  for (let i=1; i<heat.length; i++) if (heat[i] > heat[index]) index = i;
  const x = index % w, y = Math.floor(index / w), peak = heat[index];
  if (x<2 || x>w-3 || y<2 || y>h-3 || peak<=0) return {x,y,peak};
  const r = Math.round(3*sigma);
  const kernel = Array.from({length:r+1}, (_,i) => Math.exp(-i*i/(2*sigma*sigma)));
  function log(dx,dy) {
    let sum = 0;
    for (let j=Math.max(-r,-y-dy); j<=Math.min(r,h-1-y-dy); j++) {
      const start = (y+dy+j)*w+x+dx;
      let row = 0;
      for (let i=Math.max(-r,-x-dx); i<=Math.min(r,w-1-x-dx); i++) {
        row += heat[start+i]*kernel[Math.abs(i)];
      }
      sum += row*kernel[Math.abs(j)];
    }
    return Math.log(Math.max(sum,1e-10));
  }
  const c=log(0,0), dx=(log(1,0)-log(-1,0))/2, dy=(log(0,1)-log(0,-1))/2;
  const xx=(log(2,0)-2*c+log(-2,0))/4, yy=(log(0,2)-2*c+log(0,-2))/4;
  const xy=(log(1,1)-log(-1,1)-log(1,-1)+log(-1,-1))/4;
  const det=xx*yy-xy*xy;
  if (Math.abs(det)<=1e-6) return {x,y,peak};
  const clamp = v => Math.max(-1,Math.min(1,v));
  return {x:x+clamp((xy*dy-yy*dx)/det), y:y+clamp((xy*dx-xx*dy)/det), peak};
}

export function decode(heat, meta, transform) {
  const [ih,iw]=meta.input_hw, [h,w]=meta.heatmap_hw;
  if (heat.length !== meta.points.length*h*w || !heat.every(Number.isFinite)) {
    throw Error('热图形状或数值异常');
  }
  return meta.points.map(({id,label},index) => {
    const {x,y,peak} = dark(heat.subarray(index*h*w,(index+1)*h*w),w,h,meta.sigma);
    return {id,label,index,heatmap_peak:peak,
      x:(x*(iw-1)/(w-1)-transform.tx)/transform.sx,
      y:(y*(ih-1)/(h-1)-transform.ty)/transform.sy};
  });
}

// The manifest supplies the exact point groups and segment gates from posture.py.
const sub = (a,b) => [a[0]-b[0], a[1]-b[1]];
const dot = (a,b) => a[0]*b[0]+a[1]*b[1];
const cross = (a,b) => a[0]*b[1]-a[1]*b[0];
const norm = a => Math.hypot(...a);
const unit = a => a.map(v => v/Math.max(norm(a),1e-6));
const mean = nums => nums.reduce((s,v) => s+v,0)/nums.length;
const angle = v => Math.atan2(v[1],v[0]);
const wrap = v => v - Math.PI * Math.floor(v/Math.PI+0.5);
const between = (a,b) => Math.atan2(Math.abs(cross(a,b)),dot(a,b));
const length = pts => pts.slice(1).reduce((sum,p,i) => sum + norm(sub(p,pts[i])),0);

function valueOf(spec, points, minimum) {
  const group = ids => [mean(ids.map(i => points[i].x)), mean(ids.map(i => points[i].y))];
  if (spec.kind === 'chain_diff') {
    const [a,b] = spec.ids.map(chain => length(chain.map(group)));
    return Math.min(a,b) < minimum ? null : 2*(a-b)/(a+b);
  }
  const p = spec.ids.map(group);
  const diff = (i,j) => sub(p[i],p[j]);
  const distance = (i,j) => norm(diff(i,j));
  if (spec.segments.some(([i,j]) => distance(i,j)<minimum)) return null;
  switch (spec.kind) {
    case 'line': case 'vector': return angle(diff(1,0));
    case 'relline': return wrap(angle(diff(1,0))-angle(diff(3,2)));
    case 'joint': return between(diff(0,1),diff(2,1));
    case 'pair': return between(diff(1,0),diff(3,2));
    case 'offset': return dot(diff(0,1),unit(diff(3,2)))/distance(4,5);
    case 'normal': return cross(unit(diff(2,1)),diff(0,1))/distance(2,1);
    case 'normal_diff': return cross(unit(diff(5,4)),sub(diff(0,1),diff(2,3)))/distance(5,4);
    case 'ratio': return distance(0,1)/distance(2,3);
    case 'balance': {
      const a=distance(0,1), b=distance(2,1);
      return (a-b)/(a+b);
    }
    case 'mirror': {
      const axis = unit(diff(2,1));
      const errors = [];
      for (let i=3; i<p.length; i+=2) {
        const projection = dot(diff(i,0),axis);
        errors.push(norm(sub(diff(i,i+1),axis.map(v => 2*v*projection))));
      }
      return mean(errors)/distance(2,1);
    }
    case 'midline_mean': case 'midline_max': case 'bend': {
      const axis=sub(p.at(-1),p[0]), span=norm(axis);
      if (spec.kind === 'bend') return length(p)/span-1;
      const offsets=p.slice(1,-1).map(q => cross(unit(axis),sub(q,p[0]))/span);
      return spec.kind === 'midline_max' ? Math.max(...offsets.map(Math.abs)) : mean(offsets);
    }
    default: throw Error('未知的体态量类型 ' + spec.kind);
  }
}

export function measurements(points, meta, box) {
  const minimum=meta.minimum_fraction*Math.hypot(box[2],box[3]);
  return meta.measures.map(spec => {
    const raw=valueOf(spec,points,minimum);
    const value=Number.isFinite(raw) ? (spec.unit==='deg' ? raw*180/Math.PI : raw) : null;
    return {measure:spec.name,group:spec.group,unit:spec.unit,value,halfwidth95:null};
  });
}
