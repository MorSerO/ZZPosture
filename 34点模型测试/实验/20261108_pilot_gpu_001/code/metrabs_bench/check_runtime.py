from __future__ import annotations
import argparse
from pathlib import Path
from .io_utils import save_json
from .runtime import initialize


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['gpu','cpu'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    try:
        _,environment=initialize(args.device,args.cache,args.threads)
        save_json(args.output,{'state':'passed','environment':environment})
        print('TensorFlow import and real convolution check passed',flush=True)
    except Exception as exc:
        save_json(args.output,{'state':'failed','error_type':type(exc).__name__,'message':str(exc)})
        raise


if __name__=='__main__':main()
