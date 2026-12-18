import unittest
import tempfile
from pathlib import Path
from argparse import Namespace
import numpy as np
import pandas as pd
import pfas_readacross as m


class CoreTests(unittest.TestCase):
    def test_censoring(self):
        self.assertEqual(m.parse_ec50(">100"), (2, np.inf, "right"))
        self.assertEqual(m.parse_ec50("<0.1"), (-np.inf, -1, "left"))
        self.assertEqual(m.parse_ec50("1~10"), (0, 1, "interval"))
        self.assertEqual(m.parse_ec50("1e-2"), (-2, -2, "exact"))
        for bad in ["0","-1","10 mg/L","",">=0"]:
            with self.assertRaises(ValueError):
                m.parse_ec50(bad)

    def test_likelihood_direction(self):
        r = m.Observation("1",2,np.inf,"right",.5,"a")
        l = m.Observation("2",-np.inf,-1,"left",.5,"b")
        self.assertLess(m.likelihood(r,.5)[0],m.likelihood(r,.5)[-1])
        self.assertGreater(m.likelihood(l,.5)[0],m.likelihood(l,.5)[-1])
        self.assertAlmostEqual(m.posterior(m.UNIFORM,[r]).sum(),1)

    def test_own_excluded(self):
        _, f, obs, groups = m.load("data/example_synthetic.csv")
        model = m.ReadAcross(f,obs)
        key = next(iter(f))
        p, details, status, eff = model.prior(f[key])
        self.assertNotIn(key,[d["canonical_smiles"] for d in details])
        if p is not None:
            self.assertAlmostEqual(p.sum(),1)
        p, details, status, eff = model.prior(f[key],exclude=set(f))
        self.assertIsNone(p)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=Namespace(data="data/example_synthetic.csv",targets="data/example_targets.csv",
                           out=tmp,sigma=.5)
            m.audit(args)
            m.cv(args)
            m.estimate(args)
            for filename in ["audit.json","cv_predictions.csv","cv_metrics.csv","estimates.csv","analogues.csv","distributions.csv"]:
                self.assertTrue((Path(tmp)/filename).is_file())
            pred=pd.read_csv(Path(tmp)/"cv_predictions.csv")
            self.assertEqual(len(pred),18)
            est=pd.read_csv(Path(tmp)/"estimates.csv")
            self.assertEqual(len(est),3)
            self.assertEqual(est.iloc[0].n_own_observations,2)


if __name__=="__main__":
    unittest.main()
