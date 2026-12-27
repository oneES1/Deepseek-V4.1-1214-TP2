"""Optional TP2 persistent prefix tier. No worker-to-head replies on the command link.
Only the scheduler thread calls the engine. Each rank owns its native rows and checkpoints.
"""
from array import array
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import time

import qlog
from ssd_store import BUFFER, GIB, SPAN, HEX, Store, checksum, encode, fingerprint


def spans(prompt):
    plan = getattr(prompt, "media", None)
    return [(sp.row, sp.row + sp.n, sp.group, plan.items[sp.item].digest, list(plan.items[sp.item].grid))
            for sp in plan.spans] if plan else []


def keys(prompt, salt, positions):
    """One pass over all candidate cuts. Every complete visual run contributes its actual pixel identity."""
    media = spans(prompt)
    rows = memoryview(array("i", prompt)).cast("B")
    h = hmac.new(salt.encode(), b"plus-prefix-v1", "sha256")
    a = j = 0
    out = {}
    for q in sorted(set(positions)):
        if q <= 0 or q % 2 or q >= len(prompt):
            continue
        while j < len(media) and media[j][1] <= q:
            start, end = media[j][:2]
            h.update(rows[4*a:4*start])
            h.update(encode(media[j]))
            a, j = end, j + 1
        if j < len(media) and media[j][0] < q:
            continue
        h.update(rows[4*a:4*q])
        a = q
        out[q] = h.hexdigest()
    return out


def domain(salt):
    if not isinstance(salt, str) or not salt or len(salt) > 512:
        return None
    try:
        return hashlib.sha256(salt.encode()).hexdigest()
    except UnicodeError:
        return None


def ranges(q):
    for lo in range(0, q, SPAN):
        yield -1, lo, min(q, lo + SPAN)
    yield -2, 0, q


def log_failure(where, exc):
    # No file names, salts, input tokens or paths in operational logs.
    qlog.warn("ssd", f"{where} unavailable ({type(exc).__name__})")


class Rank:
    def __init__(self, eng, store, allowed, buffers, verify=False):
        self.eng, self.store, self.allowed, self.buffers, self.verify = eng, store, allowed, buffers, verify
        self.io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kv-ssd")
        self.tasks = deque()
        self.tx = None
        self.failed = False

    def _vote(self, point, ok):
        return self.eng.prefix_vote(hashlib.sha256(encode(point)).digest() if ok else b"")

    def _write(self, start, point, data):
        if start:
            self.failed = False
            self.store.abort()
        if self.failed:
            return
        try:
            if data is None:
                self.store.commit(point)
            else:
                self.store.write(point["domain"], data)
        except Exception as exc:
            self.failed = True
            self.store.abort()
            log_failure("write", exc)

    def save(self, point, slot, ck, part):
        """One idle slice per call. A new transaction waits for old buffers, never for a GPU slot."""
        q = point["q"]
        count = (q + SPAN - 1)//SPAN + 1
        start = part == 0
        done = part == count + 1
        while self.tasks and self.tasks[0][1].done():
            _, task = self.tasks.popleft()
            if task.exception():
                self.failed = True
                log_failure("writer", task.exception())
        busy = (start or done) and self.tasks or len(self.tasks) >= 2
        if not self._vote(point, not busy):
            return 0
        ok = start or (not self.failed and self.tx == point["tx"])
        try:
            if start:
                self.tx = point["tx"]
            if ok and part < count:
                idx = 1 - self.tasks[0][0] if self.tasks else 0
                kind, lo, hi = list(ranges(q))[part]
                n = self.eng.prefix_io(slot, ck if kind == -2 else kind, lo, hi, self.buffers[idx], False)
                self.tasks.append((idx, self.io.submit(self._write, start, point, self.buffers[idx][:n])))
            elif ok and not done:
                self.tasks.append((-1, self.io.submit(self._write, False, point, None)))
        except Exception as exc:
            log_failure("export", exc)
            ok = False
        if not self._vote(point, ok):
            return -1
        return 2 if done else 1

    def cancel(self):
        # The FIFO still owns any buffers it received. Unpin partial segments after those writes.
        self.tx = None
        self.tasks.append((-1, self.io.submit(self.store.abort)))

    def restore(self, point, slot, tokens, images):
        """A private slot until *both* ranks vote yes. The caller resets both on any rejection."""
        db, q = self.store, point["q"]
        ok = False
        try:
            # Concurrent writer has at most two slices. Do not let GC unlink a source during import.
            with db.lock:
                m = db.manifest(point["key"])
                if (any(m[k] != point[k] for k in ("domain", "key", "q", "tx")) or
                        m["domain"] not in self.allowed or len(tokens) != q):
                    raise ValueError("stale point")
                self.eng.prefix_reserve(slot, q)
                for part, (kind, lo, hi) in enumerate(ranges(q)):
                    view = db.read(m, part, self.buffers[part % 2])
                    self.eng.prefix_io(slot, kind, lo, hi, view, True)
                    if self.verify:
                        n = self.eng.prefix_io(slot, kind, lo, hi, view, False)
                        if n != len(view) or checksum(m["domain"], view) != m["parts"][part][0]:
                            raise ValueError("native round trip")
                        db.stats["verified_bytes"] += n
                self.eng.prefix_history(slot, tokens, images)
                db.touch(point["key"])
                ok = True
        except Exception as exc:
            log_failure("restore", exc)
        accepted = self._vote(point, ok)
        if not accepted:
            try:
                db.drop(point["key"])
            except OSError as exc:
                log_failure("invalidate", exc)
        return accepted

    def read(self, *args):
        while self.tasks:
            _, task = self.tasks.popleft()
            if task.exception():
                self.failed = True
        return self.restore(*args)


def attach(eng, rank, settings, model, table, root=Path("/work")):
    """Even if one node lacks its config/cache, install the same one-off readiness vote on both."""
    config = root / "kv-ssd.json"
    local = None
    try:
        if config.is_file():
            cfg = json.loads(config.read_bytes())
            if cfg.get("enabled"):
                allowed = set(cfg["salt_sha256"])
                if not allowed or not all(HEX.fullmatch(x) for x in allowed):
                    raise ValueError("invalid cache namespace configuration")
                db = Store(root / "kv-ssd-v1", rank, fingerprint(settings, model, table),
                           int(cfg.get("cap_gib", 32) * GIB), int(cfg.get("floor_gib", 24) * GIB))
                import torch
                bufs = [memoryview(torch.empty(BUFFER, dtype=torch.uint8, pin_memory=True).numpy()) for _ in range(2)]
                local = Rank(eng, db, allowed, bufs, bool(cfg.get("verify", False)))
    except Exception as exc:
        log_failure("startup", exc)
    eng.ssd_ready = lambda: eng.prefix_vote(hashlib.sha256(encode(sorted(local.allowed))).digest() if local else b"")
    if local:
        eng.ssd_save = local.save
        eng.ssd_read = local.read
        eng.ssd_cancel = local.cancel
    eng.ssd_local = local


class Tier:
    """Rank 0 only. Never persist an uncommitted or open fill. Check checkpoint ownership at every idle slice."""
    def __init__(self, local):
        self.local = local
        self.stats = Counter()
        self.queue = deque()
        self.active = None
        self.seconds_per_token = 1/2500
        self.seconds_per_byte = 1/(400 << 20)

    def enabled(self, r):
        return (r.lp is None and r.prompt0 is None and domain(r.salt) in self.local.allowed
                and len(r.prompt) >= (1024 if getattr(r.prompt, "media", None) else SPAN))

    def lookup(self, r, hot, busy=False):
        if not self.enabled(r) or len(r.prompt) < hot + 256:
            return None
        db = self.local.store
        d = domain(r.salt)
        entries = db.entries.copy()
        qs = {m["q"] for m in entries.values() if m["domain"] == d and m["q"] >= hot + 256}
        for q, k in reversed(keys(r.prompt, r.salt, qs).items()):
            if k in entries:
                m = entries[k]
                cost = sum(n for _, n in m["parts"]) * self.seconds_per_byte
                if cost >= (q-hot)*self.seconds_per_token or (busy and cost > 0.250):
                    self.stats["cost_skips"] += 1
                    continue
                return {field: m[field] for field in ("domain", "key", "q", "tx")}
        self.stats["misses"] += 1
        return None

    def restore(self, engine, r, slot, point):
        q = point["q"]
        images = [(a, b) for a, b, *_ in spans(r.prompt) if b <= q]
        start = time.monotonic()
        ok = engine.ssd_read(point, slot, list(r.prompt[:q]), images)
        dt = time.monotonic() - start
        self.stats["restore_seconds"] += dt
        if ok:
            self.stats["hits"] += 1
            self.stats["tokens"] += q
            self.stats["images"] += len(images)
            self.seconds_per_byte = min(1/(32 << 20), dt/(890*q + 4*1024**2))
        else:
            self.stats["fallbacks"] += 1
        qlog.info("ssd", f"{'hit' if ok else 'fallback'} · {q} rows · images {len(images)} · {dt:.3f} s")
        return ok

    def schedule(self, r, mid):
        if not self.enabled(r):
            return
        s = r.slot
        # A continuously loaded server may not get an idle slice for hours. Supersede stale
        # owners as each slot finishes, keeping at most one generation per slot in memory.
        keep = deque(job for job in self.queue if job[1] is not s and job[1].used == job[2])
        self.stats["cancelled"] += len(self.queue) - len(keep)
        self.queue = keep
        if r.t_first and len(r.prompt) - r.cached >= SPAN:
            self.seconds_per_token = max(1/50000, (r.t_first - r.t_place)/(len(r.prompt) - r.cached))
        positions = {q: k for k, (q, _) in s.ck.items() if q <= len(s.hist) and (k not in mid or q >= 65536)}
        if not positions:
            return
        # Saving only the most useful native checkpoints bounds state overhead on long prompt chains.
        top = max(positions)
        chosen = sorted((q for q in positions if positions[q] not in mid), reverse=True)[:2]
        sparse = [q for q in positions if positions[q] in mid and top-q >= 32768]
        cuts = keys(r.prompt, r.salt, chosen + [top] + sorted(sparse, reverse=True)[:3])
        for q, key in reversed(cuts.items()):
            if key in self.local.store.entries or any(job[0]["key"] == key for job in self.queue):
                continue
            point = dict(domain=domain(r.salt), key=key, q=q, tx=secrets.token_hex(16))
            self.queue.append([point, s, s.used, positions[q], 0])

    def cancel(self, eng):
        if self.active is not None:
            eng.ssd_cancel()
            self.active = None

    def tick(self, eng):
        point, s, generation, ck, part = job = self.queue[0]
        if self.active is not None and self.active != point["tx"]:
            self.cancel(eng)
        if s.req or s.used != generation or s.ck.get(ck, (None,))[0] != point["q"]:
            self.cancel(eng)
            self.queue.popleft()
            self.stats["cancelled"] += 1
            return
        status = eng.ssd_save(point, s.i, ck, part)
        if status == 0:
            return
        if status == 1:
            self.active = point["tx"]
            job[-1] += 1
            return
        if status < 0:
            eng.ssd_cancel()
        self.active = None
        self.queue.popleft()
        self.stats["saved" if status == 2 else "failed"] += 1

    def metrics(self, prefix):
        db = self.local.store
        values = {**db.stats, **self.stats, "bytes": db.used, "points": len(db.entries), "queue": len(self.queue)}
        return "".join(f"{prefix}ssd_{k} {v}\n" for k, v in values.items())
