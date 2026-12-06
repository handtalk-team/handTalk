"""원격 zip(presigned URL)에서 필요한 항목만 HTTP Range 로 받기.
usage: remote_zip.py list URL OUT.txt
       remote_zip.py get  URL OUTDIR NAMES.txt   (NAMES.txt: 받을 zip 항목 이름, 한 줄에 하나)"""
import io, os, sys, time, zipfile, shutil
import urllib.request

class RangeFile(io.RawIOBase):
    def __init__(self, url, block=8 << 20):
        self.url, self.pos, self.block = url, 0, block
        self.buf_start, self.buf = 0, b""
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with self._open(req) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
    def _open(self, req):
        for k in range(6):
            try:
                return urllib.request.urlopen(req, timeout=120)
            except Exception as e:
                if k == 5: raise
                time.sleep(5 * (k + 1))
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos
    def _fetch(self, start, n):
        end = min(self.size, start + n) - 1
        for k in range(6):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
                with self._open(req) as r:
                    data = r.read()
                if len(data) == end - start + 1:
                    return data
            except Exception:
                pass
            time.sleep(5 * (k + 1))
        raise IOError("range fetch failed")
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0: return b""
        bs, be = self.buf_start, self.buf_start + len(self.buf)
        if not (bs <= self.pos and self.pos + n <= be):
            self.buf_start, self.buf = self.pos, self._fetch(self.pos, max(n, self.block))
        o = self.pos - self.buf_start
        out = self.buf[o:o + n]; self.pos += len(out)
        return out
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)

def _name(i):
    n = i.filename
    if not (i.flag_bits & 0x800):
        try: n = n.encode("cp437").decode("utf-8")
        except Exception:
            try: n = n.encode("cp437").decode("cp949")
            except Exception: pass
    return n

if __name__ == "__main__":
    cmd, url = sys.argv[1], sys.argv[2]
    rf = RangeFile(url, block=1 << 20)
    zf = zipfile.ZipFile(io.BufferedReader(rf, 1 << 20))
    infos = zf.infolist()
    if cmd == "list":
        with open(sys.argv[3], "w", encoding="utf-8") as f:
            for i in infos:
                f.write(f"{_name(i)}\t{i.file_size}\t{i.compress_size}\t{i.compress_type}\n")
        print(len(infos), "entries,", rf.size / 1e9, "GB")
    else:
        outdir, want = sys.argv[3], set(l.strip() for l in open(sys.argv[4], encoding="utf-8") if l.strip())
        rf.block = 256 << 10
        n = 0
        for i in infos:
            nm = _name(i)
            if nm not in want: continue
            dst = os.path.join(outdir, os.path.basename(nm))
            if os.path.exists(dst) and os.path.getsize(dst) == i.file_size: continue
            with zf.open(i) as src, open(dst + ".part", "wb") as out:
                shutil.copyfileobj(src, out, 4 << 20)
            os.replace(dst + ".part", dst); n += 1
            if n % 50 == 0: print(time.strftime("%H:%M:%S"), n, "files", flush=True)
        print("done", n, flush=True)
