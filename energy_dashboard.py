"""Data preparation and reproducible ML experiments for the dashboard."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_recall_fscore_support, classification_report,
    confusion_matrix, silhouette_score)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent
SEED = 42
LABELS = ['Low Adoption', 'Medium Adoption', 'High Adoption']
INFO = {
    'primary_energy_consumption': ('Primary energy', 'TWh'),
    'energy_per_capita': ('Energy per person', 'kWh/person'),
    'co2': ('National CO₂ emissions', 'million tonnes CO₂'),
    'co2_per_capita': ('CO₂ per person', 'tonnes CO₂/person'),
    'greenhouse_gas_emissions': ('Electricity lifecycle GHG', 'million tonnes CO₂e'),
    'electricity_ghg_per_capita': ('Electricity GHG per person', 'tonnes CO₂e/person'),
    'renewables_share_energy': ('Renewable primary-energy share', '%'),
    'renewables_share_elec': ('Renewable electricity share', '%'),
    'fossil_share_energy': ('Fossil primary-energy share', '%'),
    'fossil_share_elec': ('Fossil electricity share', '%'),
    'renewables_consumption': ('Renewable primary energy', 'TWh'),
    'fossil_fuel_consumption': ('Fossil primary energy', 'TWh'),
    'solar_consumption': ('Solar primary energy', 'TWh'),
    'wind_consumption': ('Wind primary energy', 'TWh'),
    'gdp_per_capita': ('GDP per person', '2011 international $/person'),
    'population': ('Population', 'people'),
    'electricity_demand': ('Electricity demand', 'TWh'),
    'coal_consumption': ('Coal consumption', 'TWh'),
    'oil_consumption': ('Oil consumption', 'TWh'),
    'gas_consumption': ('Gas consumption', 'TWh'),
}

def existing(df, columns):
    return [c for c in columns if c in df and df[c].notna().any()]

def country_mask(df):
    codes = df.iso_code.fillna('')
    return codes.str.fullmatch('[A-Z]{3}') | codes.eq('OWID_KOS')

def prepare(raw, supplement=None):
    """Never modify caller data; quarantine ambiguous keys and retain real extremes."""
    if not {'country', 'year', 'iso_code'}.issubset(raw):
        raise ValueError('The energy CSV must contain country, year and iso_code. Use the complete OWID Energy file.')
    audit = {'input_rows': len(raw), 'exact_duplicates': int(raw.duplicated().sum())}
    df = raw.drop_duplicates().copy()
    for c in df.columns.difference(['country', 'iso_code']):
        df[c] = pd.to_numeric(df[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
    valid = df.country.notna() & df.year.notna() & df.year.mod(1).eq(0)
    audit['invalid_keys'] = int((~valid).sum())
    df = df.loc[valid].copy()
    conflicts = df.duplicated(['country', 'year'], keep=False)
    audit['conflicting_rows'] = int(conflicts.sum())
    df = df.loc[~conflicts].copy()
    df['year'] = df.year.astype(int)
    if supplement is not None:
        if not {'country', 'year'}.issubset(supplement):
            raise ValueError('The CO₂ CSV needs country and year columns.')
        sup = supplement.copy()
        sup['year'] = pd.to_numeric(sup.year, errors='coerce')
        sup = sup.drop_duplicates()
        sup = sup.loc[~sup.duplicated(['country', 'year'], keep=False)]
        cols = [c for c in ['co2', 'co2_per_capita'] if c in sup and c not in df]
        if cols:
            for c in cols: sup[c] = pd.to_numeric(sup[c], errors='coerce')
            df = df.merge(sup[['country', 'year'] + cols], on=['country', 'year'], how='left', validate='one_to_one')
    invalid = 0
    for c in df.select_dtypes(include='number'):
        df[c] = df[c].replace([np.inf, -np.inf], np.nan)
        bad = pd.Series(False, index=df.index)
        if c in ['population', 'gdp']: bad = df[c].le(0)
        elif '_share_' in c and not c.startswith('net_'): bad = df[c].lt(0) | df[c].gt(100)
        elif c.endswith(('_consumption', '_per_capita', '_electricity')) or c in ['co2', 'greenhouse_gas_emissions', 'electricity_generation']:
            bad = df[c].lt(0)
        invalid += int(bad.sum())
        df.loc[bad, c] = np.nan
    audit['invalid_measurements'] = invalid
    df = df.copy()
    formulas = [
        ('gdp_per_capita', 'gdp', 'population', 1),
        ('energy_per_capita', 'primary_energy_consumption', 'population', 1e9),
        ('co2_per_capita', 'co2', 'population', 1e6),
        ('electricity_ghg_per_capita', 'greenhouse_gas_emissions', 'population', 1e6),
        ('renewables_share_energy', 'renewables_consumption', 'primary_energy_consumption', 100),
        ('fossil_share_energy', 'fossil_fuel_consumption', 'primary_energy_consumption', 100),
    ]
    for out, num, den, factor in formulas:
        if {num, den}.issubset(df):
            values = factor * df[num].div(df[den].where(df[den].gt(0)))
            if 'share' in out: values = values.where(values.between(0, 100))
            df[out] = df[out].combine_first(values) if out in df else values
    df['year'] = df.year.astype(int)
    df = df.sort_values(['country', 'year']).reset_index(drop=True)
    countries = df.loc[country_mask(df)]
    targets = existing(countries, ['co2_per_capita', 'electricity_ghg_per_capita'])
    shares = existing(countries, ['renewables_share_energy', 'renewables_share_elec'])
    target = targets[0] if targets else None
    renew = shares[0] if shares else None
    emissions = 'co2' if target == 'co2_per_capita' else 'greenhouse_gas_emissions'
    fossil = 'fossil_share_energy' if renew == 'renewables_share_energy' else 'fossil_share_elec'
    cols = existing(countries, [emissions, target, renew, 'energy_per_capita', 'gdp_per_capita'])
    coverage = countries.dropna(subset=cols).groupby('year').country.nunique()
    if coverage.empty: raise ValueError('No country observations available for the supplied data.')
    eligible = coverage[coverage >= max(10, .8 * coverage.max())]
    common_year = int(eligible.index.max()) if not eligible.empty else int(coverage.idxmax())
    meta = dict(target=target, renew=renew, emissions=emissions, fossil=fossil,
                common_year=common_year, coverage_columns=cols)
    return df, audit, meta

def select_features(train, candidates):
    candidates = [c for c in candidates if c in train and train[c].notna().mean() >= .5 and train[c].nunique() > 1]
    corr = train[candidates].corr().abs()
    keep = []
    for c in candidates:
        if not any(corr.loc[c, k] > .95 for k in keep): keep.append(c)
    if not keep: raise ValueError('Not enough observed, varying predictor data for this experiment.')
    return keep

def pipe(model):
    return Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler()), ('model', model)])

def importances(fitted, features):
    return pd.DataFrame({'Feature': features, 'Importance': fitted.named_steps['model'].feature_importances_}).sort_values('Importance', ascending=False)

def regression(countries, target):
    if target is None: raise ValueError('No emissions-per-person target. Add the OWID CO₂ CSV to run regression.')
    data = countries.loc[countries.year.ge(1990)].dropna(subset=[target])
    years = np.sort(data.year.unique())
    if len(years) < 5: raise ValueError('Regression needs at least five observed years.')
    start = int(years[int(.8 * len(years))])
    train, test = data[data.year < start], data[data.year >= start]
    features = select_features(train, ['gdp_per_capita', 'energy_per_capita', 'population',
        'fossil_fuel_consumption', 'renewables_consumption', 'coal_consumption', 'oil_consumption', 'gas_consumption', 'electricity_demand'])
    train = train.dropna(subset=features, how='all'); test = test.dropna(subset=features, how='all')
    if len(train) < 20 or len(test) < 2: raise ValueError('Insufficient training or test observations.')
    models = {'Mean baseline': DummyRegressor(), 'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(max_depth=8, min_samples_leaf=10, random_state=SEED),
        'Random Forest': RandomForestRegressor(n_estimators=120, max_depth=14, min_samples_leaf=3, random_state=SEED, n_jobs=-1)}
    rows, predictions, imps = [], {}, {}
    for name, model in models.items():
        fitted = pipe(model).fit(train[features], train[target])
        pred = fitted.predict(test[features])
        rows.append({'Model': name, 'MAE': mean_absolute_error(test[target], pred),
            'MSE': mean_squared_error(test[target], pred), 'RMSE': np.sqrt(mean_squared_error(test[target], pred)),
            'R²': r2_score(test[target], pred), 'Train RMSE': np.sqrt(mean_squared_error(train[target], fitted.predict(train[features])))})
        frame = test[['country', 'year', target]].rename(columns={target: 'Observed'}).copy()
        frame['Predicted'] = pred; frame['Residual'] = frame.Observed - pred
        predictions[name] = frame
        if hasattr(model, 'feature_importances_'): imps[name] = importances(fitted, features)
    scores = pd.DataFrame(rows).sort_values('RMSE')
    return dict(scores=scores, predictions=predictions, importances=imps, features=features,
                train_years=(int(train.year.min()), int(train.year.max())), test_years=(int(test.year.min()), int(test.year.max())),
                train_n=len(train), test_n=len(test))

def classification(snapshot, renew):
    if renew is None: raise ValueError('No renewable share available. Use the complete OWID Energy file.')
    data = snapshot.dropna(subset=[renew])
    if len(data) < 20: raise ValueError('Choose a year with at least 20 countries reporting renewable share.')
    train, test = train_test_split(data, test_size=.25, random_state=SEED)
    q1, q2 = train[renew].quantile([1/3, 2/3])
    tied = not q1 < q2
    if tied: q1, q2 = 10., 30.
    def label(values): return pd.cut(values, [-np.inf, q1, q2, np.inf], labels=LABELS).astype(str)
    y_train, y_test = label(train[renew]), label(test[renew])
    if y_train.nunique() < 2: raise ValueError('Training data contains fewer than two adoption categories.')
    features = select_features(train, ['gdp_per_capita', 'energy_per_capita', 'population'])
    models = {'Majority baseline': DummyClassifier(strategy='most_frequent'),
        'Logistic Regression': LogisticRegression(max_iter=3000, class_weight='balanced', random_state=SEED),
        'Decision Tree': DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, class_weight='balanced', random_state=SEED),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=7, min_samples_leaf=3, class_weight='balanced', random_state=SEED, n_jobs=-1)}
    rows, matrices, reports, imps, predictions = [], {}, {}, {}, {}
    for name, model in models.items():
        fitted = pipe(model).fit(train[features], y_train)
        pred = fitted.predict(test[features])
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, pred, labels=LABELS, average='macro', zero_division=0)
        rows.append({'Model': name, 'Accuracy': accuracy_score(y_test, pred), 'Precision': precision, 'Recall': recall, 'Macro F1': f1})
        matrices[name] = confusion_matrix(y_test, pred, labels=LABELS)
        reports[name] = pd.DataFrame(classification_report(y_test, pred, labels=LABELS, output_dict=True, zero_division=0)).T
        observed = data[['country', 'year', renew]].copy()
        observed['Observed class'] = label(data[renew])
        observed['Predicted class'] = fitted.predict(data[features])
        observed['Split'] = np.where(data.index.isin(train.index), 'Training (in-sample)', 'Held-out test')
        predictions[name] = observed
        if hasattr(model, 'feature_importances_'): imps[name] = importances(fitted, features)
    counts = pd.DataFrame({'Train': y_train.value_counts(), 'Test': y_test.value_counts()}).reindex(LABELS).fillna(0).astype(int)
    return dict(scores=pd.DataFrame(rows).sort_values('Macro F1', ascending=False), matrices=matrices,
                reports=reports, importances=imps, predictions=predictions, counts=counts,
                features=features, thresholds=(float(q1), float(q2)), tied=tied, test_n=len(test))

def clustering(snapshot, meta, requested_k=0):
    features = [c for c in ['gdp_per_capita', 'energy_per_capita', meta['target'], meta['renew'], meta['fossil']]
                if c in snapshot and snapshot[c].notna().mean() >= .5 and snapshot[c].nunique() > 1]
    if len(features) < 2: raise ValueError('Clustering needs two observed, varying indicators.')
    data = snapshot.dropna(subset=features, thresh=min(3, len(features))).copy()
    if len(data) < 8: raise ValueError('Choose a year with at least eight usable country observations.')
    pre = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    Z = pre.fit_transform(data[features])
    max_k = min(9, len(data)-1, len(np.unique(Z, axis=0))-1)
    if max_k < 2: raise ValueError('Not enough distinct country profiles for clustering.')
    ks = list(range(1, max_k+1)); models = {}; rows = []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z)
        models[k] = model
        rows.append({'k': k, 'Inertia': model.inertia_, 'Silhouette': silhouette_score(Z, model.labels_) if k > 1 else np.nan})
    diagnostics = pd.DataFrame(rows)
    x = (np.array(ks)-ks[0])/(ks[-1]-ks[0])
    inertia = diagnostics.Inertia.to_numpy()
    y = (inertia-inertia[-1])/max(inertia[0]-inertia[-1], 1e-12)
    auto_k = max(2, ks[int(np.argmax((1-x)-y))])
    chosen = requested_k or auto_k
    if chosen not in models: raise ValueError(f'Choose k between 2 and {max_k} for these data.')
    model = models[chosen]; data['Cluster'] = model.labels_.astype(str)
    pca = PCA(n_components=2); coords = pca.fit_transform(Z)
    data['PC1'], data['PC2'] = coords[:, 0], coords[:, 1]
    profiles = pd.DataFrame(Z, columns=features).assign(Cluster=data.Cluster.to_numpy()).groupby('Cluster').mean()
    return dict(data=data, features=features, means=data.groupby('Cluster')[features].mean(),
                profiles=profiles, diagnostics=diagnostics, k=chosen, auto_k=auto_k,
                variance=pca.explained_variance_ratio_)
