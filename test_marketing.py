import unittest
import numpy as np
import pandas as pd
from marketing import simulate, validate, estimate, bootstrap, holm_adjust, analyze, required_sample_per_arm, business_report

class MarketingTests(unittest.TestCase):
    def test_deterministic_balanced(self):
        a=simulate(400,1); b=simulate(400,1)
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(len(a),1200)
        self.assertTrue((a.groupby(["channel","segment","assigned_ad"]).size()==100).all())
        self.assertEqual(a.customer_id.nunique(),len(a))

    def test_profit_math_and_counterfactual(self):
        df=pd.DataFrame({"customer_id":range(4),"channel":["A"]*4,"segment":["New"]*4,
               "assigned_ad":[0,0,1,1],"converted":[0,1,1,1],"revenue_inr":[0,100,100,150],
               "ad_spend_inr":[0,0,10,10]})
        r=estimate(df,.4)
        self.assertAlmostEqual(r["incremental_orders"],1)
        self.assertAlmostEqual(r["incremental_revenue_inr"],150)
        self.assertAlmostEqual(r["attributed_roas"],12.5)
        self.assertAlmostEqual(r["incremental_roas"],7.5)
        self.assertAlmostEqual(r["incremental_profit_inr"],40)
        self.assertAlmostEqual(r["marketing_roi"],2)

    def test_unequal_arms_stratified(self):
        df=pd.DataFrame({"customer_id":range(5),"channel":["A"]*5,"segment":["New"]*5,
               "assigned_ad":[0,0,1,1,1],"converted":[0,1,1,1,0],"revenue_inr":[0,100,100,150,0],
               "ad_spend_inr":[0,0,10,10,10]})
        self.assertAlmostEqual(estimate(df)["counterfactual_revenue_inr"],150)
        self.assertAlmostEqual(estimate(df)["incremental_orders"],.5)

    def test_validation(self):
        a=simulate(400)
        a.loc[a.index[0],"customer_id"]=a.loc[a.index[1],"customer_id"]
        with self.assertRaises(ValueError):validate(a)
        b=simulate(400)
        b.loc[b.assigned_ad==0,"ad_spend_inr"]=1
        with self.assertRaises(ValueError):validate(b)

    def test_holm(self):
        np.testing.assert_allclose(holm_adjust([.03,.01,.04]),[.06,.03,.06])

    def test_bootstrap_reproducible(self):
        a=simulate(400)
        self.assertEqual(bootstrap(a,replicates=100,seed=5),bootstrap(a,replicates=100,seed=5))

    def test_sparse_events_no_overconfidence(self):
        r=analyze(simulate(40),replicates=100)
        self.assertTrue((r.profit_evidence=="inconclusive").all())
    def test_sample_size(self):
        self.assertGreater(required_sample_per_arm(.05,.5),required_sample_per_arm(.05,1.0))
        with self.assertRaises(ValueError): required_sample_per_arm(.99,2)
    def test_business_report(self):
        import tempfile
        from pathlib import Path
        r=analyze(simulate(400),replicates=100)
        with tempfile.TemporaryDirectory() as p:
            f=Path(p)/"report.md"
            business_report(r,.42,"Synthetic",f,.05,1)
            self.assertIn("Approximate sample size",f.read_text())
    def test_aggregate_reconciles(self):
        r=analyze(simulate(400),replicates=100)
        for column in ["treatment_n","control_n","incremental_orders","incremental_revenue_inr","ad_spend_inr","incremental_profit_inr"]:
            self.assertAlmostEqual(r.loc[0,column],r.loc[1:,column].sum())

if __name__=="__main__": unittest.main()
