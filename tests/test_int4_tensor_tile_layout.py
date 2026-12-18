"""Independent stdlib validation of tile ownership, alignment and nibble math."""
import random
import re
import unittest
from pathlib import Path

CU=Path(__file__).resolve().parents[1]/"isocline_infer/kernels/int4_tensor_tiled.cu"
# Extract actual compiled candidate parameters directly from the launch table.
GEOMETRIES=[tuple(map(int,match)) for match in re.findall(
    r"case \d+: launch_tile<GROUP,(\d+),(\d+),(\d+),(\d+)>",CU.read_text())]


class TestTensorTileLayout(unittest.TestCase):
    def test_tile_shapes(self):
        self.assertEqual([(wm*rm*16,wn*rn*16) for wm,wn,rm,rn in GEOMETRIES],
                         [(16,64),(32,32),(32,64),(16,128)])
        self.assertTrue(all(wm*wn==4 for wm,wn,rm,rn in GEOMETRIES))

    def test_full_and_partial_output_coverage(self):
        for wm,wn,rm,rn in GEOMETRIES:
            TM,TN=16*wm*rm,16*wn*rn
            for m,n in [(1,1),(15,19),(17,65),(33,129),(64,128)]:
                seen=set()
                for br in range((m+TM-1)//TM):
                    for bc in range((n+TN-1)//TN):
                        for warp in range(4):
                            for r in range(rm):
                                for q in range(rn):
                                    for i in range(256):
                                        ri=br*TM+(warp//wn*rm+r)*16+i//16
                                        ci=bc*TN+(warp%wn*rn+q)*16+i%16
                                        if ri<m and ci<n:
                                            self.assertNotIn((ri,ci),seen)
                                            seen.add((ri,ci))
                self.assertEqual(len(seen),m*n)

    def test_little_endian_eight_nibbles(self):
        rng=random.Random(67)
        def signed(v):return ((v&15)^8)-8
        for _ in range(256):
            b=bytes(rng.randrange(256) for _ in range(4))
            scalar=[signed(v) for byte in b for v in (byte,byte>>4)]
            word=int.from_bytes(b,"little")
            vec=[signed(word>>(4*j)) for j in range(8)]
            self.assertEqual(scalar,vec)
        self.assertEqual([signed(i) for i in range(16)],list(range(8))+list(range(-8,0)))

    def test_vector_groups_and_tails(self):
        for group in (32,64,128):
            for k in (8,32,40,64,72,136,896,4864):
                groups=(k+group-1)//group
                for kk in range(0,k,64):
                    for j in range(0,64,8):
                        pos=kk+j
                        if pos+7<k:
                            self.assertEqual(pos//group,(pos+7)//group)
                            self.assertLess(pos//2+3,groups*group//2)
                            self.assertEqual((pos//2)%4,0)
                        else:
                            self.assertGreaterEqual(pos,k)

    def test_shared_alignment_and_capacity(self):
        stride=72
        for wm,wn,rm,rn in GEOMETRIES:
            TM,TN=16*wm*rm,16*wn*rn
            self.assertLess((TM+TN)*stride*2+4*256*4,48*1024)
            for offset in range(0,64,16):
                for r in range(0,max(TM,TN),16):
                    self.assertEqual((r*stride+offset)*2%32,0)
            for r in range(max(TM,TN)):
                for j in range(0,64,8):
                    self.assertEqual((r*stride+j)*2%16,0)


if __name__=="__main__":unittest.main()
