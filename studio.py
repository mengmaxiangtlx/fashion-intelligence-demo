"""仅在本机运行的时尚图像解析工作台。"""

import argparse
import base64
import io
import json
import os
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
STATIC = {
    "/": ("web/index.html", "text/html; charset=utf-8"),
    "/style.css": ("web/style.css", "text/css; charset=utf-8"),
    "/studio.js": ("web/studio.js", "text/javascript; charset=utf-8"),
    "/sources": ("examples/SOURCES.md", "text/plain; charset=utf-8"),
    "/health": ("", "text/plain"),
}
for sample in ("01-street", "02-formal", "03-harajuku", "04-sport"):
    STATIC[f"/{sample}.jpg"] = (f"examples/{sample}.jpg", "image/jpeg")
    STATIC[f"/{sample}.json"] = (f"results/{sample}/summary.json", "application/json")
    STATIC[f"/{sample}.png"] = (f"results/{sample}/person-mask.png", "image/png")

LIMIT = 20 * 1024 * 1024
SIGNATURE = b"fashion-intelligence-demo/studio-v1"
lock = threading.Lock()
models = None


def png(image):
    buf = io.BytesIO()
    image.save(buf, "PNG", compress_level=2)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def decode(data):
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP", "BMP"]) as image:
            w, h = image.size
            if w * h > 32_000_000 or max(w, h) > 20 * min(w, h) or min(w, h) < 8:
                raise ValueError("请使用 3200 万像素以内、长宽比不超过 20 倍、短边至少 8 像素的照片。")
            image = ImageOps.exif_transpose(image).convert("RGB")
            size = image.size
            image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            return image, size
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取图片。请使用完整的 JPG、PNG、WebP 或 BMP 文件。") from exc


def analyze(data, emit):
    global models
    image, original = decode(data)
    emit("input", image=png(image), original=original, loading=models is None)
    import demo

    device = demo.torch.device("cpu")
    if models is None:
        try:
            models = demo.load_models(device)
        except Exception as exc:
            raise RuntimeError("权重加载失败，请检查网络或 Torch 权重缓存后重试。") from exc
    emit("detecting")

    def detected(boxes, elapsed):
        emit("detected", boxes=boxes, seconds=elapsed)

    *_, mask, summary = demo.run(image, device, 0.50, models, on_detection=detected)
    emit("done", mask=png(mask), summary=summary)


class LocalServer(ThreadingHTTPServer):
    # Windows 的 SO_REUSEADDR 允许多个进程同时监听同一个地址。
    allow_reuse_address = os.name != "nt"


class Handler(BaseHTTPRequestHandler):
    def valid_host(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def respond(self, status, mime, data):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        if data is not None:
            self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def do_GET(self):
        if not self.valid_host() or self.path not in STATIC:
            return self.send_error(404)
        path, mime = STATIC[self.path]
        self.respond(200, mime, (ROOT / path).read_bytes() if path else SIGNATURE)

    def emit(self, event, **fields):
        line = json.dumps({"event": event, **fields}, ensure_ascii=False)
        self.wfile.write((line + "\n").encode("utf-8"))
        self.wfile.flush()

    def do_POST(self):
        if (not self.valid_host() or self.path != "/analyze" or
                self.headers.get("Origin") != f"http://{self.headers['Host']}" or
                self.headers.get("Content-Type") != "application/octet-stream"):
            return self.send_error(403)
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or not 0 < int(length) <= LIMIT:
            return self.send_error(413)
        if not lock.acquire(blocking=False):
            return self.send_error(409)
        try:
            self.connection.settimeout(45)
            self.respond(200, "application/x-ndjson; charset=utf-8", None)
            analyze(self.rfile.read(int(length)), self.emit)
        except (ConnectionError, TimeoutError):
            pass
        except ValueError as exc:
            self.emit("error", message=str(exc))
        except Exception as exc:
            traceback.print_exc()
            message = "解析失败，请检查启动窗口中的错误信息和依赖后重试。"
            if isinstance(exc, RuntimeError) and str(exc).startswith("权重加载失败"):
                message = str(exc)
            if isinstance(exc, (ImportError, OSError)):
                message = "模型环境未就绪，请按 README 安装 PyTorch 和 TorchVision 后重新启动。"
            self.emit("error", message=message)
        finally:
            lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="启动后打开默认浏览器")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    url = f"http://127.0.0.1:{args.port}"
    try:
        server = LocalServer(("127.0.0.1", args.port), Handler)
    except OSError:
        try:
            with build_opener(ProxyHandler({})).open(url + "/health", timeout=2) as response:
                if response.read(100) != SIGNATURE:
                    raise ValueError()
        except (OSError, ValueError):
            sys.exit("端口不可用。请用 python studio.py --port 8766 --open 选择其他端口。")
        if args.open:
            webbrowser.open(url)
        print("工作台已在运行", url)
        return
    print(f"织镜 · 时尚图像解析工作台  {url}\n保持窗口开启，用 Ctrl+C 退出。", flush=True)
    if args.open:
        webbrowser.open(url)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
