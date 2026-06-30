from pathlib import Path
from ultralytics import YOLO


def convert_yolo_to_onnx(pt_path: str, output_path: str, imgsz: int = 640, batch: int = 1):
    """Convert a YOLOv8 PyTorch model to ONNX using the Ultralytics Python API."""
    pt_path = Path(pt_path)
    output_path = Path(output_path)

    if not pt_path.exists():
        raise FileNotFoundError(f"PyTorch model not found: {pt_path}")

    if output_path.is_dir():
        output_path = output_path / pt_path.with_suffix(".onnx").name

    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(pt_path))
    export_result = model.export(
        format="onnx",
        imgsz=imgsz,
        batch=batch,
        simplify=True,
        dynamic=False,
        opset=14,
        project=str(output_path.parent),
        name=output_path.stem,
    )

    if isinstance(export_result, list):
        exported_path = Path(export_result[0])
    else:
        exported_path = Path(export_result)

    if not exported_path.exists():
        raise RuntimeError(f"ONNX export failed, no file created at {exported_path}")

    if exported_path != output_path:
        exported_path.replace(output_path)

    return str(output_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert YOLOv8 PyTorch model to ONNX.")
    parser.add_argument("--pt", required=True, help="Path to YOLO PyTorch model (.pt)")
    parser.add_argument("--output", required=True, help="Destination ONNX model path")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=1, help="Batch size")
    args = parser.parse_args()

    print("Converting YOLO model to ONNX...")
    out_path = convert_yolo_to_onnx(args.pt, args.output, imgsz=args.imgsz, batch=args.batch)
    print(f"Saved ONNX model to: {out_path}")
