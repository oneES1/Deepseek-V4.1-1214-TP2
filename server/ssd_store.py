"""Private, disposable rank-local prefix store. Only authenticated metadata, hashes and native KV bytes.
One writer. A content-addressed object is immutable once linked; a manifest is the last atomic rename.
"""
from collections import Counter
from pathlib import Path
import hashlib
import hmac
import json
import os
import re
import shutil
import threading
import time
import uuid

SPAN = 8192
BUFFER = 8 << 20
GIB = 1 << 30
HEX = re.compile("[a-f0-9]{64}")
MAX_META = 65536


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()


def fingerprint(settings, model, table):
    """The launcher verifies the weight manifests. Also detect replacement of a local shard or Engram file."""
    h = hashlib.sha256(encode(["plus-prefix-v1", settings]))
    root = Path(model)
    for path in [Path(table)] + [root / name for name in (
            "config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
            "model.safetensors.index.json", "SHA256SUMS", "ABLIT.json", "ablit/SHA256SUMS")]:
        if path.is_file():
            h.update(path.name.encode())
            with path.open("rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
    for path in sorted([*root.glob("*.safetensors"), *root.glob("ablit/*.safetensors"), *Path("/engram").glob("*")]):
        st = path.stat()
        h.update(encode([str(path), st.st_size, st.st_mtime_ns]))
    return h.hexdigest()


def _write(path, buf):
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("xb", buffering=0) as out:
            os.fchmod(out.fileno(), 0o600)
            data = memoryview(buf)
            while data:
                n = out.write(data)
                if not n:
                    raise OSError("short write")
                data = data[n:]
            os.fsync(out.fileno())
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _durable(root):
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Store:
    def __init__(self, root, rank, fingerprint, cap=32*GIB, floor=24*GIB):
        self.root, self.rank, self.fingerprint = Path(root), rank, fingerprint
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.is_symlink() or self.root.stat().st_mode & 0o077:
            raise OSError("prefix directory must be private")
        self.cap, self.floor = cap, floor
        self.lock = threading.RLock()
        key = self.root / "local.key"
        if not key.exists():
            _write(key, os.urandom(32))
        self.secret = key.read_bytes()
        if len(self.secret) != 32:
            raise ValueError("bad cache key")
        self.entries, self.refs, self.sizes, self.stats = {}, Counter(), {}, Counter()
        self.used = 0
        self.pending = []
        for p in self.root.glob("*.tmp"):
            p.unlink(missing_ok=True)
        for p in sorted(self.root.glob("*.json"), key=lambda x: x.stat().st_mtime_ns):
            try:
                meta = self.manifest(p.stem)
                for d, n in meta["parts"]:
                    if self.blob(d).stat().st_size != n:
                        raise ValueError("truncated object")
            except (OSError, ValueError, TypeError, KeyError):
                p.unlink(missing_ok=True)
                continue
            self.entries[p.stem] = meta
            self.refs.update(d for d, _ in meta["parts"])
            self.used += p.stat().st_size
        for p in self.root.glob("*.blk"):
            if not self.refs[p.stem]:
                p.unlink()
            else:
                self.sizes[p.stem] = p.stat().st_size
                self.used += self.sizes[p.stem]
        self.room(0)

    def blob(self, d):
        if not HEX.fullmatch(d):
            raise ValueError("bad object id")
        return self.root / (d + ".blk")

    def manifest(self, key):
        if not HEX.fullmatch(key):
            raise ValueError("bad point id")
        with (self.root / (key + ".json")).open("rb") as f:
            tag, body = f.read(32), f.read(MAX_META + 1)
        if len(body) > MAX_META or not hmac.compare_digest(hmac.digest(self.secret, body, "sha256"), tag):
            raise ValueError("bad metadata")
        m = json.loads(body)
        q = m["q"]
        if (m["model"] != self.fingerprint or m["rank"] != self.rank or m["key"] != key or
                not 0 < q <= 1048576 or q % 2 or len(m["parts"]) != (q+SPAN-1)//SPAN + 1 or
                any(not HEX.fullmatch(d) or not 0 < n <= BUFFER for d, n in m["parts"])):
            raise ValueError("incompatible metadata")
        return m

    def _release(self, parts):
        for d, _ in parts:
            self.refs[d] -= 1
            if not self.refs[d]:
                del self.refs[d]
                self.blob(d).unlink(missing_ok=True)
                self.used -= self.sizes.pop(d)

    def drop(self, key):
        with self.lock:
            if key in self.entries:
                path = self.root / (key + ".json")
                m = self.entries[key]
                path.unlink(missing_ok=True)
                self.used -= 32 + len(encode(m))
                del self.entries[key]
                self._release(m["parts"])
                self.stats["evictions"] += 1

    def room(self, n):
        if n > self.cap:
            raise OSError("cache limit")
        while self.used + n > self.cap or shutil.disk_usage(self.root).free < self.floor + n:
            if not self.entries:
                if n:
                    raise OSError("low disk")
                break
            self.drop(next(iter(self.entries)))

    def abort(self):
        with self.lock:
            parts, self.pending = self.pending, []
            self._release(parts)

    def write(self, domain, data):
        """Runs on the single I/O thread. Include the trust domain in the object name."""
        d = checksum(domain, data)
        with self.lock:
            path = self.blob(d)
            if d not in self.sizes or not path.is_file() or path.stat().st_size != len(data):
                self.room(len(data))
                _write(path, data)
                self.used += len(data) - self.sizes.get(d, 0)
                self.sizes[d] = len(data)
                self.stats["written_bytes"] += len(data)
            else:
                self.stats["reused_bytes"] += len(data)
            self.refs[d] += 1
            self.pending.append([d, len(data)])

    def commit(self, point):
        with self.lock:
            key = point["key"]
            m = dict(point, model=self.fingerprint, rank=self.rank, parts=self.pending)
            if len(self.pending) != (m["q"] + SPAN - 1)//SPAN + 1:
                raise ValueError("incomplete prefix")
            body = encode(m)
            if len(body) > MAX_META:
                raise ValueError("oversized metadata")
            self.drop(key)
            self.room(32 + len(body))
            _durable(self.root)
            _write(self.root / (key + ".json"), hmac.digest(self.secret, body, "sha256") + body)
            self.used += 32 + len(body)
            self.entries[key], self.pending = m, []
            _durable(self.root)
            self.stats["commits"] += 1

    def read(self, m, part, buf):
        d, size = m["parts"][part]
        view = buf[:size]
        path = self.blob(d)
        with path.open("rb", buffering=0) as f:
            if f.readinto(view) != size or f.read(1) or checksum(m["domain"], view) != d:
                # Do not reuse this object when rebuilding from a fresh prefill.
                path.unlink(missing_ok=True)
                raise ValueError("bad KV bytes")
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        self.stats["read_bytes"] += size
        return view

    def touch(self, key):
        os.utime(self.root / (key + ".json"), None)
        self.entries[key] = self.entries.pop(key)


def checksum(domain, data):
    h = hashlib.sha256(bytes.fromhex(domain))
    h.update(data)
    return h.hexdigest()
