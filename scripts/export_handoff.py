"""Create separate verified CPU bundles and evaluation handoff from a finished run."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.models.handoff import export_handoff
import json

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    print(json.dumps(export_handoff(args.run,args.out),indent=2))
