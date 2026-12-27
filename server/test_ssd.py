"""CPU-only disk and cooperative TP2 tests. Run with python3 server/test_ssd.py"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import time
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from ssd_store import Store, SPAN
from ssd_prefix import Rank, Tier, keys, domain


class Prompt(list):
    pass


def visual(pixel='red', start=500, n=500):
    p = Prompt([1]*9000)
    p.media = NS(items=[NS(grid=(2,2,1,1), digest=pixel)], spans=[NS(row=start, n=n, group=0, item=0)])
    return p


class CacheTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.pt = dict(domain=domain("private"), key="a"*64, q=SPAN, tx="abcd")
        self.db = Store(self.path, 0, "test", floor=0)

    def fill(self, key, byte):
        self.db.write(self.pt['domain'], b"common")
        self.db.write(self.pt['domain'], byte)
        self.db.commit(dict(self.pt, key=key*64))

    def test_media(self):
        base = keys(visual(), "a", [102,500,512,1000,2000,9000,8999])
        self.assertEqual(set(base), {102,500,1000,2000})
        self.assertEqual(base[2000], keys(visual(), "a", [2000])[2000])
        for p in [visual('blue'),visual(start=600),Prompt([1]*9000)]:
            cuts = keys(p,'a',[500,2000])
            self.assertEqual(cuts[500],base[500])
            self.assertNotEqual(cuts[2000],base[2000])
        self.assertNotEqual(base[2000], keys(visual(),'b',[2000])[2000])

    def test_disk(self):
        self.fill('a', b'a')
        self.fill('b', b'b')
        self.assertEqual(len(self.db.sizes),3)
        self.db.touch('a'*64)
        self.db.cap = self.db.used
        self.db.room(1)
        self.assertEqual(list(self.db.entries),['a'*64])
        self.assertEqual(len(self.db.sizes),2)
        self.db.cap = 0
        self.assertRaises(OSError,self.db.write,self.pt['domain'],b'new')
        (self.path/'broken.tmp').write_bytes(b'bad')
        (self.path/'orphan.blk').touch()
        db=Store(self.path,0,'test',floor=0)
        self.assertEqual(len(db.entries),1)
        self.assertEqual(db.used,self.db.used)
        self.assertFalse((self.path/'broken.tmp').exists())
        self.assertFalse((self.path/'orphan.blk').exists())
        self.assertFalse(Store(self.path,0,'other model',floor=0).entries)

    def test_invalid_metadata(self):
        self.fill('a',b'abc')
        f = self.path/('a'*64+'.json')
        f.write_bytes(f.read_bytes()[:-1])
        self.assertFalse(Store(self.path,0,'test',floor=0).entries)

    def test_interrupted(self):
        self.db.write(self.pt['domain'],b"abc")
        self.assertRaises(ValueError,self.db.commit,self.pt)
        self.db.abort()
        self.assertEqual(self.db.used,0)
        self.assertFalse(self.db.entries)

    def test_policy(self):
        t = Tier(NS(allowed={domain('private')},store=self.db))
        r = NS(lp=None,prompt0=None,salt=None,prompt=visual(),t_first=None)
        self.assertFalse(t.enabled(r))
        r.salt='private'
        self.assertTrue(t.enabled(r))
        r.slot=NS(i=0,used=5,req=None,ck={3:(8200,2)},hist=r.prompt)
        t.schedule(r,set())
        for generation in range(6,106):
            r.slot.used=generation
            t.schedule(r,set())
        self.assertEqual(len(t.queue),1)
        self.assertIsNone(domain(chr(0xd800)))
        r.slot.used=106
        t.tick(None)
        self.assertFalse(t.queue)
        self.assertEqual(t.stats['cancelled'],101)
        r.lp=1
        self.assertFalse(t.enabled(r))

    def test_late_arrival(self):
        r = NS(lp=None, prompt0=None, salt='private', prompt=visual())
        key = keys(r.prompt,r.salt,[8200])[8200]
        self.db.entries[key] = dict(self.pt,key=key,q=8200,parts=[('a', 14<<20)])
        tier = Tier(NS(allowed={domain(r.salt)},store=self.db))
        self.assertEqual(tier.lookup(r,0,busy=True)['q'],8200)
        self.assertIsNone(tier.lookup(r,8192,busy=True))
        tier.seconds_per_byte = 1/(40<<20)
        self.assertIsNone(tier.lookup(r,0,busy=True))
        self.assertIsNotNone(tier.lookup(r,0))

    def test_tp2(self):
        barrier, votes = Barrier(2, timeout=3), [None,None]

        class Engine:
            def __init__(self, rank):
                self.rank = rank
                self.loaded = {}

            def prefix_vote(self, tag):
                votes[self.rank] = tag
                barrier.wait()
                ok = bool(tag) and votes[0] == votes[1]
                barrier.wait()
                return ok

            def prefix_io(self, sl, kind, lo, hi, view, load):
                idx = 'state' if kind != -1 else lo
                if load:
                    self.loaded[idx] = bytes(view)
                else:
                    data = self.loaded.get(idx, bytes([self.rank, int(kind != -1)]))
                    view[:len(data)] = data
                return 2

            def prefix_reserve(self, sl, q):
                self.loaded.clear()

            def prefix_history(self, sl, tok, images):
                self.history = (len(tok),images)

        ranks = [Rank(Engine(i),Store(self.path/str(i),i,'test',floor=0),{self.pt['domain']},
                      [memoryview(bytearray(64)) for _ in range(2)],True) for i in range(2)]
        for r in ranks:
            self.addCleanup(r.io.shutdown)
        with ThreadPoolExecutor(max_workers=2) as pool:
            def both(method,*args):
                jobs = [pool.submit(getattr(r,method),self.pt,*args) for r in ranks]
                a,b = [j.result(timeout=5) for j in jobs]
                self.assertEqual(a,b)
                return a
            for part in range(4):
                for _ in range(200):
                    result = both('save',1,2,part)
                    if result:
                        break
                    time.sleep(.001)
                self.assertEqual(result, 2 if part==3 else 1)
            for r in ranks:
                r.store = Store(r.store.root,r.eng.rank,'test',floor=0)
            args = (1,[3]*SPAN,[(2,6)])
            self.assertTrue(both('read',*args))
            for i,r in enumerate(ranks):
                self.assertEqual(r.eng.loaded['state'],bytes([i,1]))
                self.assertEqual(r.eng.loaded[0],bytes([i,0]))
                self.assertEqual(r.eng.history,(SPAN,[(2,6)]))
            next(ranks[1].store.root.glob('*.blk')).write_bytes(b'XX')
            self.assertFalse(both('read',*args))
            self.assertTrue(all(not r.store.entries for r in ranks))


if __name__ == '__main__':
    unittest.main()
