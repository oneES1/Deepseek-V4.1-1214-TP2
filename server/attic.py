"""Opt-in per-rank Spark Attic weight lease. Only a one-shot, offline helper sees the root-only key.
The regular engine user receives a memory fd and the lifetime socket over a private Unix socket.
No keys, addresses, or descriptors are passed over the TP link or in Docker environment variables.
"""
import contextlib
import hashlib
import os
import re
import shlex
import socket
import struct
import sys

SIZE = 2038 << 20
PROTO_SHA = "675e204ce3a336c6df9a0dc2c2432b3bc19926575c829bb32596cee9c6e2890c"  # spark-attic 0.1.9 _proto.py
TAG = "PLUS_ATTIC_HANDOFF"


def peer_uid(conn):
    return struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))[1]


def helper(uid):
    """Isolated Python (-I -S), no GPU, network, Linux capabilities, service credentials or writable mounts."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as dst:
        dst.settimeout(5)
        dst.connect("/recipient")
        if peer_uid(dst) != uid:
            raise RuntimeError("wrong recipient")
        with open("/opt/attic/protocol.py", "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != PROTO_SHA:
                raise RuntimeError("unexpected spark-attic protocol version")
        sys.path.insert(0, "/opt/attic")
        import protocol
        settings = protocol.Settings.from_env({"SPARK_ATTIC_KEY_FILE": "/attic.key"})
        with protocol.Attic(settings) as client:
            s = client.status()
            if (s.get("name") != "spark-attic" or s.get("mode") != "heap" or s.get("state") != "ready"
                    or not s.get("validated") or s.get("candidate") or s.get("largest", 0) < SIZE):
                raise RuntimeError("no validated heap of the requested size")
            fd = client.alloc(SIZE)  # the official client checks the daemon's returned size
            try:
                socket.send_fds(dst, [str(SIZE).encode()], [fd, client._sock.fileno()])
            finally:
                os.close(fd)


def deliver(ctl, rank, token, ids):
    """Called immediately after starting this rank. The listener has a finite timeout on every error."""
    uid, gid = map(int, ids.split(":"))
    path = f"{ctl.work[rank]}/.attic-{token}.sock"
    mounts = [(path, "/recipient"),
              ("/usr/local/share/spark-attic/python/spark_attic/_proto.py", "/opt/attic/protocol.py"),
              ("/run/spark-attic", "/run/spark-attic"), ("/etc/spark-attic/key", "/attic.key")]
    cmd = ["docker", "run", "--rm", "-i", "--pull=never", "--network=none", "--read-only", "--cap-drop=ALL",
           "--security-opt=no-new-privileges", "--user", f"0:{gid}", "-e", "NVIDIA_VISIBLE_DEVICES=void"]
    for src, target in mounts:
        cmd += ["--mount", f"type=bind,src={src},dst={target},readonly"]
    cmd += [ctl.tag, "python3", "-I", "-S", "-B", "-", str(uid)]
    sock = shlex.quote(path)
    wait = f"for i in $(seq 1 100); do test -S {sock} && break; sleep .1; done; test -S {sock} || exit 1; "
    script = shlex.quote(f"{ctl.repo[rank]}/server/attic.py")
    return ctl.sh(rank, wait + shlex.join(cmd) + " < " + script, timeout=25).returncode == 0


class Lease:
    def __init__(self):
        self.fd = self.peer = -1

    def receive(self):
        token = os.environ.pop(TAG, "")
        if not token:
            return
        if not re.fullmatch("[0-9a-f]{24}", token):
            raise ValueError("invalid Attic rendezvous")
        path = f"/work/.attic-{token}.sock"
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.bind(path)
            try:
                os.chmod(path, 0o660)
                listener.listen(1)
                listener.settimeout(20)
                conn, _ = listener.accept()
                with conn:
                    if peer_uid(conn) != 0:
                        raise RuntimeError("wrong helper uid")
                    conn.settimeout(8)
                    msg, fds, flags, _ = socket.recv_fds(conn, 32, 2, socket.MSG_CMSG_CLOEXEC)
                    try:
                        if (flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(fds) != 2
                                or msg != str(SIZE).encode()):
                            raise RuntimeError("no full lease")
                        for fd in fds:
                            os.set_inheritable(fd, False)
                    except Exception:
                        for fd in fds:
                            os.close(fd)
                        raise
                    self.fd, self.peer = fds
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(path)

    def after_init(self, active):
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
        if not active:
            self.close()

    def close(self):
        # On the success path this follows eng.close(): all graphs and mappings are already gone.
        for fd in (self.fd, self.peer):
            if fd >= 0:
                os.close(fd)
        self.fd = self.peer = -1


if __name__ == "__main__":
    try:
        helper(int(sys.argv[1]))
    except Exception as exc:
        # Neither secrets nor the daemon's reply belong in logs.
        print(f"Attic handoff unavailable ({type(exc).__name__})", file=sys.stderr)
        sys.exit(1)
