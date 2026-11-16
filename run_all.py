"""Execute all chapters, saving plots, metrics and markdown reports."""
import argparse
import importlib
import json
from pathlib import Path
from datetime import datetime,timezone

def execute(chapter):
    module=importlib.import_module(f"chapters.ch{chapter:02d}")
    print(f"Running chapter {chapter:02d}",flush=True)
    result=module.run()
    Path("results").mkdir(exist_ok=True)
    (Path("results")/f"ch{chapter:02d}_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,default=float),encoding="utf-8")
    return result

def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--chapter",type=int,choices=range(1,14))
    group.add_argument("--all",action="store_true")
    args=parser.parse_args()
    for chapter in (range(1,14) if args.all else [args.chapter]):
        execute(chapter)

if __name__=="__main__":
    main()
