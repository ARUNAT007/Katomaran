import os
import urllib.request

MODELS = {
    "models/yolov8n-face.onnx": "https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8n-face-lindevs.onnx",
    "models/yolov8n-face.pt": "https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8n-face-lindevs.pt",
    "models/yolov8n.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt",
    "models/arcface.onnx": "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/arcface/model/arcfaceresnet100-8.onnx"
}

def main():
    os.makedirs("models", exist_ok=True)
    for path, url in MODELS.items():
        if not os.path.exists(path) or os.path.getsize(path) < 1000:
            print(f"[Downloading] {path} from {url}...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as resp, open(path, "wb") as f:
                f.write(resp.read())
            print(f"[Done] {path} ({os.path.getsize(path)} bytes)")
        else:
            print(f"[Found] {path} ({os.path.getsize(path)} bytes)")

if __name__ == "__main__":
    main()
