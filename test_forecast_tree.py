import unittest
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from marketing import simulate
from forecast_tree import forecast, train_tree, FEATURES, draw_summary, draw_tree

class ForecastTreeTests(unittest.TestCase):
    @staticmethod
    def anchor(revenue=1000):
        return pd.DataFrame([{'channel':'Overall','ad_spend_inr':100,
            'incremental_revenue_inr':revenue,'incremental_revenue_ci_low':revenue-200,
            'incremental_revenue_ci_high':revenue+200}])
    def test_anchor_and_profit_identity(self):
        r=forecast(self.anchor(),[100],.42).set_index('scenario')
        self.assertAlmostEqual(r.loc['Base','incremental_revenue_inr'],1000)
        self.assertAlmostEqual(r.loc['Base','incremental_profit_inr'],320)
        self.assertAlmostEqual(r.loc['Base','marketing_roi'],3.2)
        self.assertAlmostEqual(r.loc['Base','base_anchor_profit_low_inr'],236)
        self.assertAlmostEqual(r.loc['Base','base_anchor_profit_high_inr'],404)
    def test_zero_and_diminishing_returns(self):
        r=forecast(self.anchor(),[0,100,200],elasticity=.8)
        b=r[r.scenario=='Base'].set_index('budget_inr')
        self.assertEqual(b.loc[0,'incremental_profit_inr'],0)
        self.assertTrue(np.isnan(b.loc[0,'marketing_roi']))
        self.assertTrue(b.loc[200,'extrapolated_beyond_observed_spend'])
        self.assertLess(b.loc[200,'incremental_revenue_inr'],2000)
        self.assertGreater(b.loc[200,'incremental_revenue_inr'],1000)
    def test_stress_bounds_even_negative_revenue(self):
        for rev in [-1000,1000]:
            r=forecast(self.anchor(rev),[100]).set_index('scenario')
            self.assertLess(r.loc['Conservative','incremental_profit_inr'],r.loc['Base','incremental_profit_inr'])
            self.assertGreater(r.loc['Optimistic','incremental_profit_inr'],r.loc['Base','incremental_profit_inr'])
    def test_invalid_parameters(self):
        for args in [([301],), ([-1],), ([np.nan],), ([100,100],)]:
            with self.assertRaises(ValueError): forecast(self.anchor(),*args)
        with self.assertRaises(ValueError):forecast(self.anchor(),[100],margin=1.2)
        with self.assertRaises(ValueError):forecast(self.anchor(),[100],elasticity=0)
    def test_tree_features_split_and_reproducibility(self):
        d=simulate(4000,2026)
        m, scores, imp, ex=train_tree(d,seed=4)
        _, scores2, imp2, ex2=train_tree(d,seed=4)
        pd.testing.assert_frame_equal(scores,scores2)
        pd.testing.assert_frame_equal(imp,imp2)
        pd.testing.assert_frame_equal(ex,ex2)
        self.assertEqual(list(m.feature_names_in_),FEATURES)
        self.assertEqual(set(scores.model), {'Prior-only baseline','Decision tree','Random forest'})
        self.assertTrue((scores.test_customers==len(d)//4).all())
        self.assertEqual(scores.iloc[0].test_customers,len(d)//4)
        self.assertEqual(scores.iloc[0].train_customers,3*len(d)//4)
        self.assertAlmostEqual(scores.iloc[0].roc_auc,.5)
        self.assertLessEqual(m.named_steps['tree'].get_depth(),3)
        self.assertTrue(set(imp.feature_group).issubset(FEATURES))
        self.assertEqual(set(imp.model), {'Decision tree','Random forest'})
        self.assertEqual(set(ex.model), {'Decision tree','Random forest'})
        self.assertTrue(ex.predicted_probability_ad.between(0,1).all())
        np.testing.assert_allclose(ex.illustrative_prediction_difference_pp,
                                  100*(ex.predicted_probability_ad-ex.predicted_probability_no_ad))
    def test_sparse_tree_guard(self):
        with self.assertRaises(ValueError):train_tree(simulate(20))
    def test_graphics_work(self):
        m,s,_,_=train_tree(simulate(4000))
        p=forecast(self.anchor(),[75,100,125])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            draw_summary(p,s,path/'s.png','Test synthetic data')
            draw_tree(m,path/'t.png','Test synthetic data')
            self.assertGreater((path/'s.png').stat().st_size,1000)
            self.assertGreater((path/'t.png').stat().st_size,1000)

if __name__ == '__main__': unittest.main()
