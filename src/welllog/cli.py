"""Command line interface for tracing a dark curve in a grayscale image."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from .tracer import trace_curve

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="input raster image (Pillow supported formats)")
    parser.add_argument("--max-step",type=int,default=4)
    parser.add_argument("--smoothness",type=float,default=2.0)
    parser.add_argument("--min-confidence",type=float,default=0.0)
    parser.add_argument("--output",default="trace.json")
    args=parser.parse_args(argv)
    try:
        from PIL import Image
    except ImportError as exc:
        parser.error("Install Pillow to read image files: pip install Pillow")
    image=Image.open(args.image).convert("L")
    trace=trace_curve(list(image.getdata()[i:i+image.width] for i in range(0,image.width*image.height,image.width)),
                      max_step=args.max_step,smoothness=args.smoothness,
                      min_confidence=args.min_confidence)
    payload={"image":str(Path(args.image)),"width":image.width,"height":image.height,
             "confidence":trace.confidence,"mean_cost":trace.mean_cost,
             "points":[{"x":x,"y":y} for x,y in trace.points]}
    Path(args.output).write_text(json.dumps(payload,indent=2)+"\n")
    print(f"Wrote {len(trace.points)} points (confidence={trace.confidence:.3f}) to {args.output}")

if __name__=="__main__": main()
