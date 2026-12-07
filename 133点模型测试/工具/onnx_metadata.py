"""Read ONNX shapes and initializer counts without materializing weight arrays."""
from __future__ import annotations

from collections import Counter
import math
import mmap
from pathlib import Path


def varint(data, pos):
    value=shift=0
    while pos<len(data):
        byte=data[pos];pos+=1
        value|=(byte&127)<<shift
        if byte<128:return value,pos
        shift+=7
        if shift>70:raise ValueError('invalid protobuf integer')
    raise ValueError('truncated protobuf integer')


def fields(data):
    pos=0
    while pos<len(data):
        key,pos=varint(data,pos);number,wire=key>>3,key&7
        if wire==0:value,pos=varint(data,pos)
        elif wire==1:value=data[pos:pos+8];pos+=8
        elif wire==2:
            size,pos=varint(data,pos)
            value=data[pos:pos+size];pos+=size
        elif wire==5:value=data[pos:pos+4];pos+=4
        else:raise ValueError('unsupported protobuf wire type')
        if pos>len(data):raise ValueError('truncated protobuf field')
        yield number,wire,value


def first(data, number, default=None):
    return next((v for n,_,v in fields(data) if n==number),default)


def string(data):
    return bytes(data).decode('utf-8')


def tensor_info(data):
    tensor=first(first(data,2),1)
    shape=first(tensor,2)
    dims=[]
    for n,_,dimension in fields(shape):
        if n!=1:continue
        value=first(dimension,1)
        dims.append(value if value is not None else string(first(dimension,2,b'')))
    return {'name':string(first(data,1)),'dtype':first(tensor,1),'shape':dims}


def initializer(data):
    dims=[];dtype=None;name='';external={}
    for n,w,v in fields(data):
        if n==1:
            if w==0:dims.append(v)
            else:
                pos=0
                while pos<len(v):
                    value,pos=varint(v,pos);dims.append(value)
        elif n==2:dtype=v
        elif n==8:name=string(v)
        elif n==13:external[string(first(v,1))]=string(first(v,2))
    return {'name':name,'dtype':dtype,'shape':dims,'elements':math.prod(dims),'external':external}


def scan(data):
    graph=first(data,7)
    if graph is None:raise ValueError('ONNX graph missing')
    inputs=[];outputs=[];tensors=[];ops=Counter()
    for n,_,value in fields(graph):
        if n==11:inputs.append(tensor_info(value))
        elif n==12:outputs.append(tensor_info(value))
        elif n==5:tensors.append(initializer(value))
        elif n==1:ops[string(first(value,4))]+=1
    float_types={1,10,11,16,17,18,19,20}
    return {'inputs':inputs,'outputs':outputs,'initializer_count':len(tensors),
            'floating_initializer_elements':sum(t['elements'] for t in tensors if t['dtype'] in float_types),
            'initializers_by_dtype':dict(Counter(str(t['dtype']) for t in tensors)),
            'external_tensors':[t for t in tensors if t['external']],
            'initializer_shapes_with_133':[{'name':t['name'],'shape':t['shape']} for t in tensors if 133 in t['shape']],
            'operation_counts':dict(ops),'method':'read-only protobuf metadata scan; no tensor payload loading'}


def inspect(path):
    with Path(path).open('rb') as stream, mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as data:
        return scan(memoryview(data))
