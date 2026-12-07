"""Read-only SavedModel protobuf inventory without importing TensorFlow."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import struct
import tarfile
from pathlib import Path, PurePosixPath


def varint(buffer, pos):
    result = shift = 0
    while True:
        byte = buffer[pos]
        pos += 1
        result |= (byte & 127) << shift
        if byte < 128:
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError('invalid protobuf integer')


def fields(buffer):
    buffer = memoryview(buffer)
    pos = 0
    while pos < len(buffer):
        key, pos = varint(buffer, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = varint(buffer, pos)
        elif wire == 1:
            value, pos = buffer[pos:pos+8], pos+8
        elif wire == 2:
            length, pos = varint(buffer, pos)
            value, pos = buffer[pos:pos+length], pos+length
        elif wire == 5:
            value, pos = buffer[pos:pos+4], pos+4
        else:
            raise ValueError('unsupported protobuf wire type')
        yield number, wire, value


def values(buffer, number):
    return [v for n, _, v in fields(buffer) if n == number]


def first(buffer, number, default=None):
    return next((v for n, _, v in fields(buffer) if n == number), default)


def text(value):
    return bytes(value).decode('utf-8')


def signed(value):
    return value-(1 << 64) if value >= (1 << 63) else value


def shape(buffer):
    if buffer is None:
        return None
    if first(buffer,3,0):
        return None
    return [signed(first(dim, 1, 0)) for dim in values(buffer, 2)]


DTYPES = {1:'float32',2:'float64',3:'int32',4:'uint8',5:'int16',6:'int8',7:'string',8:'complex64',9:'int64',10:'bool',19:'float16',20:'resource'}


def structured(buffer):
    if buffer is None:
        return None
    for number, wire, value in fields(buffer):
        if number == 1:
            return None
        if number == 11:
            return struct.unpack('<d', value)[0]
        if number == 12:
            return (value >> 1) ^ -(value & 1)
        if number == 13:
            return text(value)
        if number == 14:
            return bool(value)
        if number == 31:
            return {'shape':shape(value)}
        if number == 32:
            return {'dtype':DTYPES.get(value,value)}
        if number == 33:
            return {'tensor':text(first(value,1,b'')), 'shape':shape(first(value,2)), 'dtype':DTYPES.get(first(value,3),first(value,3))}
        if number in (51,52):
            return [structured(v) for v in values(value,1)]
        if number in (53,54):
            mapping = {}
            for entry in values(value, 1 if number == 53 else 2):
                mapping[text(first(entry,1))] = structured(first(entry,2))
            return mapping
        if number == 34:
            return {'type_spec_class':first(value,1), 'state':structured(first(value,2)), 'name':text(first(value,3,b''))}
    return {'unknown_structured_fields':[n for n,_,_ in fields(buffer)]}


def children(node):
    return {text(first(ref,2,b'')):first(ref,1,0) for ref in values(node,1) if first(ref,2,b'')}


def static_graph(pb):
    meta = first(pb,2)
    info = first(meta,1)
    graph = first(meta,2)
    nodes = values(graph,1)
    functions = values(first(graph,2,b''),1)
    ops = collections.Counter()
    graph_nodes = {}
    for node in nodes:
        graph_nodes[text(first(node,1,b''))] = node
        ops[text(first(node,2,b''))] += 1
    for function in functions:
        for node in values(function,3):
            ops[text(first(node,2,b''))] += 1
    object_graph = first(meta,7)
    objects = values(object_graph,1)
    root_children = children(objects[0])
    concretes = {}
    for entry in values(object_graph,2):
        name = text(first(entry,1))
        value = first(entry,2)
        concretes[name] = {'input_signature':structured(first(value,3)), 'output_signature':structured(first(value,4))}
    methods = {}
    for name in ['estimate_poses','estimate_poses_batched','detect_poses','detect_poses_batched']:
        if name not in root_children:
            continue
        obj = objects[root_children[name]]
        func = first(obj,6)
        spec = first(func,2)
        methods[name] = {'fullargspec':structured(first(spec,1)), 'declared_input_signature':structured(first(spec,5)),
                         'concrete_functions':{text(n):concretes.get(text(n)) for n in values(func,1)}}
    def read_constant(node_id):
        constant = first(objects[node_id],9)
        if constant is None:
            return None
        opname = text(first(constant,1))
        node = graph_nodes[opname]
        for entry in values(node,5):
            if text(first(entry,1)) == 'value':
                attr = first(entry,2)
                tensor = first(attr,8)
                return [text(v) for v in values(tensor,8)]
        return None
    skeletons = {}
    if 'per_skeleton_joint_names' in root_children:
        for name,node_id in children(objects[root_children['per_skeleton_joint_names']]).items():
            if name == 'gpa_34':
                skeletons[name] = read_constant(node_id)
    variable_info = {}
    for i,obj in enumerate(objects):
        variable = first(obj,7)
        if variable is not None:
            dims = shape(first(variable,2))
            variable_info[i] = {'name':text(first(variable,6,b'')), 'dtype':DTYPES.get(first(variable,1),first(variable,1)),
                                'shape':dims,'elements':math.prod(dims),'trainable':bool(first(variable,3,0))}
    def reachable(start):
        seen = set()
        todo = [start]
        while todo:
            i = todo.pop()
            if i in seen:
                continue
            seen.add(i)
            todo.extend(children(objects[i]).values())
        return seen
    totals = {}
    for name,start in [('whole_saved_model',0)] + [(n,root_children[n]) for n in ('crop_model','detector') if n in root_children]:
        selected = [variable_info[i] for i in reachable(start) if i in variable_info]
        totals[name] = {'variables':len(selected),'elements':sum(v['elements'] for v in selected),
                        'trainable_elements':sum(v['elements'] for v in selected if v['trainable']),
                        'floating_point_elements':sum(v['elements'] for v in selected if v['dtype'] in ('float16','float32','float64')),
                        'trainable_floating_point_elements':sum(v['elements'] for v in selected if v['trainable'] and v['dtype'] in ('float16','float32','float64')),
                        'dtypes':dict(collections.Counter(v['dtype'] for v in selected))}
    return {'tensorflow_export_version':text(first(info,5,b'')), 'root_attributes':sorted(root_children),
            'method_signatures':methods, 'selected_skeletons':skeletons, 'variable_totals':totals,
            'unique_ops':len(ops),'operation_counts':dict(sorted(ops.items())),
            'custom_op_candidates':[op for op in ops if any(x in op.lower() for x in ['addons','resampl','warp','custom'])],
            'top_level_graph_nodes':len(nodes),'function_definitions':len(functions),'saved_objects':len(objects)}


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):
            h.update(chunk)
    return h.hexdigest()


def inspect_archive(path):
    files=[]
    graph=None
    roots=set()
    with tarfile.open(path,'r|gz') as archive:
        for member in archive:
            p = PurePosixPath(member.name)
            if p.is_absolute() or '..' in p.parts or member.issym() or member.islnk():
                raise ValueError('unsafe member')
            if not member.isfile():
                continue
            h = hashlib.sha256()
            blocks=[] if p.name == 'saved_model.pb' else None
            with archive.extractfile(member) as stream:
                for chunk in iter(lambda:stream.read(1048576),b''):
                    h.update(chunk)
                    if blocks is not None:
                        blocks.append(chunk)
            files.append({'path':member.name,'bytes':member.size,'sha256':h.hexdigest()})
            if blocks is not None:
                graph = static_graph(b''.join(blocks))
                roots.add(str(p.parent))
    if len(roots)!=1 or graph is None:
        raise ValueError('ambiguous SavedModel graph')
    return {'archive':path.name,'archive_bytes':path.stat().st_size,'archive_sha256':sha_file(path),
            'saved_model_subdir':roots.pop(),'unpacked_bytes':sum(f['bytes'] for f in files),'files':files,'static':graph}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--archives',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError('preserve prior inventory')
    records=[]
    for path in sorted(args.archives.glob('*.tar.gz')):
        row=inspect_archive(path)
        records.append(row)
        print(json.dumps({'archive':row['archive'],'root':row['saved_model_subdir'],'bytes':row['archive_bytes'],
                          'tf_export':row['static']['tensorflow_export_version'],'custom_ops':row['static']['custom_op_candidates'],
                          'variable_totals':row['static']['variable_totals']},ensure_ascii=False),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'date':'2026-11-08','method':'read-only protobuf wire inspection; no TensorFlow load or inference','models':records},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
