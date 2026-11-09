#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import tempfile
import unittest
import numpy
from scipy.spatial.transform import Rotation
from pyscf import gto, scf, lib, df, mp, cc


def setUpModule():
    global mol, eri
    mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='cc-pvdz',
                verbose=5, output='/dev/null')
    eri = mol.intor('int2e', aosym='s4')


def tearDownModule():
    global mol, eri
    mol.stdout.close()
    del mol, eri


def _build(m, tau=1e-5):
    return df.CD(m, tau=tau).build()._cderi


def _benzene(basis, rot=numpy.eye(3)):
    r, R = 1.396, 2.479
    ang = numpy.arange(6) * numpy.pi / 3
    atoms = ([('C', rot.dot((r*numpy.cos(a), r*numpy.sin(a), 0))) for a in ang]
             + [('H', rot.dot((R*numpy.cos(a), R*numpy.sin(a), 0))) for a in ang])
    return gto.M(atom=atoms, basis=basis, verbose=0)


class KnownValues(unittest.TestCase):
    def test_accuracy(self):
        # every assembled integral within tau
        for tau in (1e-4, 1e-6):
            c = df.CD(mol, tau=tau).build()
            L = c._cderi
            self.assertLessEqual(abs(eri - L.T.dot(L)).max(), tau)
            self.assertEqual(c.metric_chol.shape, (L.shape[0],) * 2)
            self.assertEqual(sum(U.shape[1] for _, U in c.pivots), L.shape[0])

    def test_compact_columns(self):
        # in-place removal of columns from the rows of a flat buffer
        n, ncol = 7, 11
        buf = numpy.random.default_rng(0).random(n * ncol + 13)
        ref = buf[:n*ncol].reshape(n, ncol).copy()
        keep = numpy.array([0, 3, 4, 9, 10])
        for blksize in (1, 3, None):
            b = buf.copy()
            out = df.cd._compact_columns(b, n, ncol, keep, blksize)
            self.assertTrue(numpy.shares_memory(out, b))
            self.assertAlmostEqual(abs(out[:n] - ref[:, keep]).max(), 0, 14)

    def test_scf(self):
        # the CD mean field is the RHF of the assembled integrals L^T L
        mf = scf.RHF(mol).density_fit(with_df=df.CD(mol, tau=1e-6))
        e_cd = mf.run(conv_tol=1e-11).e_tot
        L = mf.with_df._cderi
        ref = scf.RHF(mol)
        ref._eri = L.T.dot(L)
        self.assertAlmostEqual(e_cd, ref.run(conv_tol=1e-11).e_tot, 9)
        self.assertAlmostEqual(e_cd, -76.02676639601, 8)

    def test_ccsd(self):
        # post-HF methods that take the vectors from with_df reuse them: CCSD
        # of the CD mean field is the CCSD of the assembled integrals
        mf = scf.RHF(mol).density_fit(with_df=df.CD(mol, tau=1e-6)).run(conv_tol=1e-11)
        e_cd = cc.CCSD(mf).run(conv_tol=1e-10).e_corr
        L = mf.with_df._cderi
        ref = scf.RHF(mol)
        ref._eri = L.T.dot(L)
        ref.run(conv_tol=1e-11)
        self.assertAlmostEqual(cc.CCSD(ref).run(conv_tol=1e-10).e_corr, e_cd, 8)

    def test_mp2(self):
        # DF-MP2 reuses the vectors of the CD mean field
        mf = scf.RHF(mol).density_fit(with_df=df.CD(mol, tau=1e-6)).run(conv_tol=1e-11)
        e_cd = mp.MP2(mf).run().e_corr
        L = mf.with_df._cderi
        ref = scf.RHF(mol)
        ref._eri = L.T.dot(L)
        ref.run(conv_tol=1e-11)
        self.assertAlmostEqual(mp.MP2(ref).run().e_corr, e_cd, 10)

    def test_no_auxmol(self):
        # no atom-centred auxiliary basis: code that would build its own
        # auxiliary-basis integrals (e.g. DF-MP2 with an unbuilt with_df)
        # fails instead of silently ignoring the CD
        c = df.CD(mol, tau=1e-6)
        self.assertRaises(NotImplementedError, getattr, c, 'auxmol')
        self.assertRaises(NotImplementedError, getattr, c, 'auxbasis')
        mf = scf.RHF(mol).density_fit(with_df=c).run()
        pt = mp.MP2(mf)
        pt.with_df = df.CD(mol, tau=1e-6)       # not built
        self.assertRaises(NotImplementedError, pt.run)

    def test_rotation_invariance(self):
        rot = Rotation.from_euler('zyx', [0.7, 1.1, -0.4]).as_matrix()
        e = []
        for m in (_benzene('6-31g'), _benzene('6-31g', rot)):
            mf = scf.RHF(m).density_fit(with_df=df.CD(m, tau=1e-4))
            e.append(mf.run(conv_tol=1e-11).e_tot)
        self.assertAlmostEqual(e[1], e[0], 9)

    def test_point_group_symmetry(self):
        # the pivots are closed under the point group: the degeneracies of D6h
        # benzene (e1g HOMO, e2u LUMO, ...) are exact in the CD mean field
        m = _benzene('6-31g')
        mf = scf.RHF(m).density_fit(with_df=df.CD(m, tau=1e-4))
        e = mf.run(conv_tol=1e-11).mo_energy
        de = numpy.diff(e)
        pairs = numpy.where(de < 1e-5)[0]
        nocc = m.nelectron // 2
        self.assertIn(nocc - 2, pairs)
        self.assertLess(de[pairs].max(), 1e-10)

    def test_save_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, 'cderi.h5')
            cd = df.CD(mol, tau=1e-5)
            cd._cderi_to_save = fn
            e1 = scf.RHF(mol).density_fit(with_df=cd).run().e_tot
            self.assertEqual(df.CD.cderi_shape(fn)[1], mol.nao*(mol.nao+1)//2)
            cd = df.CD(mol)
            cd._cderi = fn
            e2 = scf.RHF(mol).density_fit(with_df=cd).run().e_tot
            self.assertAlmostEqual(e2, e1, 10)

    def test_outcore(self):
        # vectors written in blocks of pairs (df.DF layout): the same vectors
        from pyscf.ao2mo.outcore import _load_from_h5g
        import h5py
        c = df.CD(mol, tau=1e-6).build()
        L = c._cderi
        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, 'cderi.h5')
            log = lib.logger.new_logger(c, 0)
            for blksize in (7, 100, None):
                c._rebuild_outcore(mol, c.pivots, fn, 4000, log, blksize)
                with h5py.File(fn, 'r') as f:
                    nblk = len(f['j3c'])
                    L1 = _load_from_h5g(f['j3c'], 0, L.shape[0])
                self.assertAlmostEqual(abs(L1 - L).max(), 0, 12)
                if blksize == 7:
                    self.assertGreater(nblk, 1)

    def test_max_memory(self):
        # the estimate fails before the decomposition; with force the check
        # while the vectors are made still raises
        c = df.CD(mol, tau=1e-8)
        c.max_memory = lib.current_memory()[0] - 100
        with self.assertRaisesRegex(MemoryError, 'estimated'):
            c.build()
        c.force = True
        self.assertRaises(MemoryError, c.build)

    def test_memory_estimate(self):
        # on the high side: above the number of vectors
        for tau in (1e-3, 1e-4, 1e-6, 1e-8):
            L = _build(mol, tau)
            self.assertGreater(df.cd.estimate_nvec(mol.nao, tau), L.shape[0])

    def test_not_supported(self):
        c = df.CD(mol, tau=1e-4)
        dm = numpy.eye(mol.nao)
        self.assertRaises(NotImplementedError, c.get_jk, dm, omega=.3)


if __name__ == "__main__":
    print("Full Tests for Cholesky-decomposed ERIs")
    unittest.main()
