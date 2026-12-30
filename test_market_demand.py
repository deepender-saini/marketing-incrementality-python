import unittest
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from market_demand import (simulate,validate,feature_history,split_months,evaluate,plan,scenario_features,
                           default_scenarios,metrics,rank_metrics,MODELS,FEATURES,TARGET,plot_summary,best_area_product_plans)

class MarketDemandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=simulate(48,2026);cls.d=feature_history(cls.raw)
        cls.selected,cls.report,cls.details=evaluate(cls.d,2026)
    def test_balanced_reproducible_panel(self):
        pd.testing.assert_frame_equal(self.raw,simulate(48,2026))
        self.assertEqual(len(self.raw),48*6*4)
        self.assertTrue((self.raw.units_sold<=self.raw.planned_stock_units).all())
        self.assertFalse(self.raw.duplicated(['month','region','product']).any())
    def test_temporal_lags_no_leakage(self):
        self.assertNotIn(TARGET,FEATURES);self.assertNotIn("revenue_inr",FEATURES)
        g=self.raw[(self.raw.region=='Noida')&(self.raw['product']=='Regular 8-pack')].sort_values("month")
        row=self.d[(self.d.region=='Noida')&(self.d['product']=='Regular 8-pack')].sort_values("month").iloc[0]
        self.assertEqual(row.lag_1,g.iloc[11].units_sold);self.assertEqual(row.lag_12,g.iloc[0].units_sold)
        self.assertAlmostEqual(row.rolling_3,g.iloc[9:12].units_sold.mean())
        changed=self.raw.copy();changed.loc[changed.month==changed.month.max(),TARGET]=0
        pd.testing.assert_frame_equal(self.d[FEATURES],feature_history(changed)[FEATURES])
    def test_chronological_disjoint_split(self):
        t,v,h=split_months(self.d);self.assertLess(t.month.max(),v.month.min());self.assertLess(v.month.max(),h.month.min())
        self.assertEqual(len(t)+len(v)+len(h),len(self.d));self.assertEqual(h.month.nunique(),6)
    def test_invalid_data(self):
        with self.assertRaises(ValueError):validate(pd.concat([self.raw,self.raw.iloc[[0]]]))
        with self.assertRaises(ValueError):validate(self.raw.drop(index=0))
        x=self.raw.copy();x.loc[0,'units_sold']=x.loc[0,'planned_stock_units']+1
        with self.assertRaises(ValueError):validate(x)
    def test_shared_holdout_models_selection(self):
        self.assertEqual(set(self.report.model),set(MODELS))
        a=self.report[self.report.split=='Validation'];b=self.report[self.report.split=='Test']
        self.assertEqual(self.selected,a.sort_values(["mae_units","model"]).iloc[0].model)
        self.assertEqual(b.rows.nunique(),1);self.assertEqual(b.start_month.nunique(),1)
        self.assertEqual(len(self.details),len(MODELS)*b.iloc[0].rows)
        self.assertTrue((self.details.predicted_units_sold>=0).all())
        self.assertTrue((self.details.predicted_units_sold<=self.details.planned_stock_units+1e-8).all())
    def test_scenario_formula_primary_rank_support(self):
        p=default_scenarios(self.raw);f=scenario_features(self.raw,p)
        self.assertTrue((f.month==self.raw.month.max()+pd.offsets.MonthBegin(1)).all())
        self.assertFalse(f.outside_observed_univariate_range.any())
        p.loc[p.index[0],'ad_spend_inr']=1e8
        self.assertTrue(scenario_features(self.raw,p).loc[0,"outside_observed_univariate_range"])
        plans=plan(self.raw,self.selected,scenarios=p)
        np.testing.assert_allclose(plans.predicted_contribution_after_ads_inr,
             plans.predicted_units_sold*(plans.effective_price_inr-plans.unit_cost_inr)-plans.ad_spend_inr)
        outside=plans[plans.outside_observed_univariate_range]
        self.assertTrue(outside.in_support_rank_by_units.isna().all())
        eligible=plans[~plans.outside_observed_univariate_range]
        self.assertTrue(eligible.predicted_units_sold.is_monotonic_decreasing)
        self.assertTrue((plans.predicted_units_sold<=plans.planned_stock_units+1e-8).all())
        self.assertEqual(len(best_area_product_plans(plans)),6*4)
    def test_metrics_and_product_rank(self):
        self.assertEqual(metrics([5,15],[5,10])["mae_units"],2.5)
        self.assertEqual(metrics([5,15],[5,10])["wape"],.25)
        d=pd.DataFrame({"month":[pd.Timestamp("2024-01-01")]*2,"region":["A"]*2,
                        "product":["P1","P2"],"units_sold":[5,15]})
        self.assertEqual(rank_metrics(d,[4,10])["top_product_hit_rate"],1)
    def test_visualization(self):
        plans=plan(self.raw,self.selected)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'plot.png';plot_summary(self.report,plans,p,'Synthetic test')
            self.assertGreater(p.stat().st_size,1000)

if __name__=='__main__':unittest.main()
