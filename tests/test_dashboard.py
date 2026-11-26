"""Meaningful smoke tests: python -m unittest discover -s tests -v."""
import unittest
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest
from energy_dashboard import prepare, country_mask

ROOT = Path(__file__).resolve().parents[1]

class DataTests(unittest.TestCase):
    def test_cleaning_and_emissions_scope(self):
        raw = pd.read_csv(ROOT/'owid-energy-data.csv')
        sup = pd.read_csv(ROOT/'owid-co2-data.csv')
        df, audit, meta = prepare(raw, sup)
        self.assertEqual(meta['target'], 'co2_per_capita')
        self.assertFalse(df.duplicated(['country','year']).any())
        self.assertFalse(df.loc[country_mask(df), 'country'].eq('World').any())
        fallback, _, fallback_meta = prepare(raw)
        self.assertEqual(fallback_meta['target'], 'electricity_ghg_per_capita')
        self.assertNotIn('co2_per_capita', fallback)
        self.assertEqual(len(raw), audit['input_rows'])

    def test_invalid_schema_is_actionable(self):
        with self.assertRaisesRegex(ValueError, 'country, year and iso_code'):
            prepare(pd.DataFrame({'value':[1]}))

class AppTests(unittest.TestCase):
    def assert_healthy(self, app):
        self.assertFalse(list(app.exception), [e.message for e in app.exception])
        self.assertFalse(list(app.error), [e.value for e in app.error])

    def test_views_and_interactions(self):
        app = AppTest.from_file(str(ROOT/'app.py'), default_timeout=120).run()
        self.assert_healthy(app)
        for page in ['Country explorer', 'India transition', 'Data & methodology']:
            app.radio(key='page').set_value(page).run()
            self.assert_healthy(app)
        app.radio(key='page').set_value('Country explorer').run()
        app.multiselect(key='countries').set_value([]).run()
        self.assert_healthy(app)
        self.assertTrue(any('Select at least one' in i.value for i in app.info))
        app.radio(key='page').set_value('Overview').run()
        app.checkbox(key='use_co2').set_value(False).run()
        self.assert_healthy(app)
        self.assertTrue(any('Electricity-GHG alternative' in w.value for w in app.warning))

    def test_all_ml_experiments(self):
        app = AppTest.from_file(str(ROOT/'app.py'), default_timeout=180).run()
        app.radio(key='page').set_value('Machine learning').run()
        for kind in ['Regression','Classification','Clustering']:
            app.radio(key='experiment').set_value(kind).run()
            app.button(key='run_model').click().run(timeout=180)
            self.assert_healthy(app)
            self.assertGreater(len(app.dataframe), 0)
            result = app.session_state['experiment_result'][1]
            self.assertGreater(len(result['features']), 1)
            if kind=='Regression':
                self.assertLess(result['train_years'][1],result['test_years'][0])
                self.assertNotIn('co2_per_capita',result['features'])
                self.assertEqual(len(result['scores']),4)
            if kind=='Classification':
                self.assertNotIn('renewables_share_energy',result['features'])
                self.assertNotIn('fossil_share_energy',result['features'])
                self.assertEqual(len(result['scores']),4)
            if kind=='Clustering':
                self.assertGreaterEqual(result['k'],2)
                self.assertFalse(result['data'].country.duplicated().any())
        # Changing the year invalidates the visible experiment result.
        app.selectbox(key='comparison_year').set_value(2020).run()
        self.assert_healthy(app)
        self.assertTrue(any('Select Run experiment' in c.value for c in app.caption))

if __name__=='__main__': unittest.main()
