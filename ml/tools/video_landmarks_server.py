"""
영상 → 손 좌표 추출용 작은 로컬 서버 (client/tools/extract_video.html 짝)
=====================================================================
앱이 쓰는 것과 같은 MediaPipe Hands(JS)를 브라우저에서 돌려, 영상 파일마다 프레임별 손 좌표 JSON 을 만든다.
handTalk 서버를 켜지 않고 이것만 켜면 된다 (127.0.0.1 전용).

usage:
  python ml/tools/video_landmarks_server.py --videos D:/clips --out D:/clips_lm [--port 8765]
  → 브라우저에서 http://127.0.0.1:8765/tools/extract_video.html?list=default

--videos 아래의 *.mp4 / *.webm 와 프레임 폴더(*.jpg + fps.txt)를 (하위 폴더 포함) 모두 처리하고, 이미 결과가 있는 영상은 건너뛴다.
결과: --out/<영상 상대경로>.json  ({fps, width, height, duration, frames:[{t, right, left}]})
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLIENT = ROOT / "client"


def make_handler(videos: Path, out: Path):
    class H(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(CLIENT), **k)

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            p = urllib.parse.urlparse(self.path).path
            if p.startswith("/api/list/"):
                items = []
                for f in sorted(videos.rglob("*")):
                    if f.suffix.lower() not in (".mp4", ".webm", ".mov", ".avi"):
                        continue
                    rel = f.relative_to(videos).as_posix()
                    if (out / (rel + ".json")).exists():
                        continue
                    items.append({"url": "/videos/" + urllib.parse.quote(rel), "out": rel})
                # 프레임 폴더 (000000.jpg ... + fps.txt): 브라우저가 못 여는 영상은 프레임으로 풀어 넣는다
                for fp in sorted(videos.rglob("fps.txt")):
                    d = fp.parent
                    rel = d.relative_to(videos).as_posix()
                    if (out / (rel + ".json")).exists():
                        continue
                    jpgs = sorted(d.glob("*.jpg"))
                    items.append({"frames": "/videos/" + urllib.parse.quote(rel) + "/", "n": len(jpgs),
                                  "names": [j.name for j in jpgs], "fps": float(fp.read_text().strip()),
                                  "out": rel})
                return self._json(items)
            if p.startswith("/videos/"):
                f = (videos / urllib.parse.unquote(p[len("/videos/"):])).resolve()
                if videos.resolve() not in f.parents or not f.is_file():
                    return self.send_error(404)
                data = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(f.name)[0] or "video/mp4")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            return super().do_GET()

        def do_POST(self):
            if urllib.parse.urlparse(self.path).path != "/api/save":
                return self.send_error(404)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            rel = body["out"]
            dst = (out / (rel + ".json")).resolve()
            if out.resolve() not in dst.parents:
                return self.send_error(400)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(body.get("data") or {"error": body.get("error")}, ensure_ascii=False),
                           encoding="utf-8")
            return self._json({"ok": True})

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    videos, out = Path(a.videos), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(videos, out))
    print(f"http://127.0.0.1:{a.port}/tools/extract_video.html?list=default", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
