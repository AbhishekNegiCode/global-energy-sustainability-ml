"""Run with: python -m streamlit run app.py"""
import io
import hashlib
import html
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from energy_dashboard import (ROOT, INFO, LABELS, existing, country_mask, prepare,
                              regression, classification, clustering)

st.set_page_config(page_title='Energy Atlas | Global Sustainability', page_icon='🌍', layout='wide')
st.markdown('''<style>
.block-container {padding-top:4rem; max-width:1500px; padding-bottom:3rem}
h1 {letter-spacing:-.045em; font-weight:750!important; font-size:2.8rem!important}
h2 {letter-spacing:-.025em}
[data-testid="stMetric"] {background:white; border:1px solid #dce5ec; border-radius:14px; padding:18px 20px}
[data-testid="stMetricLabel"] {color:#526777}
[data-testid="stMetricValue"] {font-size:1.85rem}
[data-testid="stSidebar"] {border-right:1px solid #dce5ec}
@media (max-width:1100px) {
[data-testid="stHorizontalBlock"] {flex-wrap:wrap}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {flex:1 1 220px!important; width:auto!important; min-width:0!important}
}
[data-testid="stMetricLabel"] p {white-space:normal!important}
.hero {background:#102f40; color:#fff; padding:26px 30px; border-radius:18px; margin:0 0 24px}
.hero p {color:#cee3e9; max-width:800px; margin-bottom:0; font-size:1rem}
.eyebrow {font-size:.8rem; font-weight:700; letter-spacing:.14em; color:#087f73; margin-bottom:8px}
.hero .eyebrow {color:#6edaca}
.note {background:#e7f5f1; border-left:3px solid #087f73; padding:15px 18px; border-radius:6px; margin:12px 0 20px; line-height:1.6}
</style>''', unsafe_allow_html=True)
PALETTE = ['#087f73', '#2563a6', '#e28b30', '#9b59a1', '#bd4b56', '#60758c']
alt.data_transformers.disable_max_rows()

def label(c): return INFO.get(c, (c.replace('_', ' ').title(), 'value'))[0]
def unit(c): return INFO.get(c, ('', 'value'))[1]
def title(c): return f'{label(c)} ({unit(c)})'
def note(text): st.markdown(f'<div class="note">{html.escape(text)}</div>', unsafe_allow_html=True)
def draw(chart, height=320):
    st.altair_chart(chart.properties(height=height).configure_axis(labelFontSize=12, titleFontSize=13, gridColor='#e6edf2').configure_view(strokeWidth=0), width='stretch')

def lines(frame, cols, group='country', height=320):
    cols = existing(frame, cols)
    if not cols:
        st.info('No observations for this indicator in the selected period.'); return
    data = frame[['year', group]+cols].melt(id_vars=['year', group], var_name='Indicator', value_name='Value').dropna(subset=['Value'])
    if data.empty:
        st.info('No observations in this period.'); return
    data['Series'] = data[group] if len(cols)==1 else data.Indicator.map(label)
    chart = alt.Chart(data).mark_line(strokeWidth=2.5).encode(
        x=alt.X('year:Q', title='Year', axis=alt.Axis(format='d', tickMinStep=1)),
        y=alt.Y('Value:Q', title=title(cols[0]) if len(cols)==1 else unit(cols[0]), scale=alt.Scale(zero=False)),
        color=alt.Color('Series:N', scale=alt.Scale(range=PALETTE), legend=alt.Legend(title=None, orient='bottom')),
        tooltip=[alt.Tooltip('year:Q', format='d'), 'Series:N', alt.Tooltip('Value:Q', format=',.2f')]).interactive()
    draw(chart, height)
    st.caption('Hover for values; scroll to zoom. Lines connect reported observations; gaps are not imputed.')

def download(frame, name, key):
    st.download_button('Download CSV', frame.to_csv(index=False).encode(), name, 'text/csv', key=key)

def metrics(frame, columns, year):
    for container, c in zip(st.columns(len(columns)), columns):
        series = frame.loc[frame.year.eq(year), c].dropna() if c in frame else pd.Series(dtype=float)
        with container:
            value = series.iloc[0] if not series.empty else None
            st.metric(label(c), 'No data' if value is None else f'{value:,.1f}', help=f'{unit(c)} · {year}')
            st.caption(f'{unit(c)} · {year}')

@st.cache_data(show_spinner=False)
def load_data(energy_bytes, co2_bytes, use_co2, stamp):
    raw = pd.read_csv(io.BytesIO(energy_bytes)) if energy_bytes is not None else pd.read_csv(ROOT/'owid-energy-data.csv')
    sup = None
    if use_co2:
        if co2_bytes is not None: sup = pd.read_csv(io.BytesIO(co2_bytes))
        elif (ROOT/'owid-co2-data.csv').exists(): sup = pd.read_csv(ROOT/'owid-co2-data.csv')
    df, audit, meta = prepare(raw, sup)
    digest = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()[:12]
    return df, raw, audit, meta, digest

@st.cache_data(show_spinner=False, max_entries=8)
def run_model(kind, data, meta, k):
    if kind == 'Regression': return regression(data, meta['target'])
    if kind == 'Classification': return classification(data, meta['renew'])
    return clustering(data, meta, k)

with st.sidebar:
    st.markdown('## ◉ Energy Atlas')
    st.caption('GLOBAL ENERGY · SUSTAINABLE DEVELOPMENT')
    page = st.radio('Workspace', ['Overview', 'Country explorer', 'India transition', 'Machine learning', 'Data & methodology'], key='page')
    st.divider()
    with st.expander('Data sources', expanded=False):
        st.caption('Bundled OWID CSVs load automatically. Uploads stay in this server session and are not written to disk.')
        energy_upload = st.file_uploader('Replace energy CSV', type=['csv'], key='energy_upload')
        use_co2 = st.checkbox('Include national CO₂ supplement', value=True, key='use_co2')
        co2_upload = st.file_uploader('Replace CO₂ supplement', type=['csv'], key='co2_upload')
    st.caption('SDG 7 · Affordable & Clean Energy\n\nSDG 13 · Climate Action')

try:
    stamps = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in [ROOT/'owid-energy-data.csv', ROOT/'owid-co2-data.csv'] if p.exists())
    df, raw, audit, meta, digest = load_data(energy_upload.getvalue() if energy_upload else None,
        co2_upload.getvalue() if co2_upload else None, use_co2, stamps)
except (ValueError, OSError, pd.errors.ParserError) as exc:
    st.error(f'Unable to load data: {exc}')
    st.info('Place owid-energy-data.csv beside app.py, or upload the complete energy CSV from the sidebar.')
    st.stop()

countries = df.loc[country_mask(df)].copy()
world = df.loc[df.country.eq('World')].copy()
TARGET, RENEW, FOSSIL, EMISSIONS = (meta[k] for k in ['target', 'renew', 'fossil', 'emissions'])
years = sorted(countries.year.unique())
with st.sidebar:
    st.divider()
    year = st.selectbox('Comparison year', years, index=years.index(meta['common_year']), key='comparison_year',
        help='Applies to rankings, country comparisons, classification and clustering. Regression keeps its full chronological split.')
    st.caption(f'Recommended: {meta["common_year"]} · latest year retaining ≥80% of peak joint indicator coverage when at least 10 countries are available.')
    st.caption(f'Dataset ID · {digest}')
snapshot = countries[countries.year.eq(year)].copy()
if TARGET == 'electricity_ghg_per_capita':
    st.warning('Electricity-GHG alternative active. These emissions cover electricity lifecycle greenhouse gases, not national CO₂. Add the CO₂ supplement for the original project target.')
elif TARGET is None:
    st.warning('No emissions target is available. Energy exploration remains available; add a CO₂ supplement for regression.')
if RENEW == 'renewables_share_elec': st.info('Renewable adoption uses electricity share because primary-energy share is unavailable.')

if page == 'Overview':
    st.markdown('<div class="eyebrow">GLOBAL ENERGY OBSERVATORY</div>', unsafe_allow_html=True)
    st.title('The world’s energy transition')
    st.markdown('<div class="hero"><div class="eyebrow">ENERGY • DEVELOPMENT • CLIMATE</div><h2>A changing energy system. An uneven transition.</h2><p>Explore how energy demand, renewable adoption and emissions move together — then compare countries and investigate the patterns with machine learning.</p></div>', unsafe_allow_html=True)
    st.caption(f'WORLD SNAPSHOT · {year} · Published World observations, never the sum of overlapping regions')
    metric_cols = existing(df, ['primary_energy_consumption', EMISSIONS, RENEW, FOSSIL])
    if metric_cols: metrics(world, metric_cols, year)
    left, right = st.columns([1.65, 1])
    with left:
        with st.container(border=True):
            st.subheader('The long view')
            options = existing(world, ['primary_energy_consumption', EMISSIONS, 'renewables_consumption', 'fossil_fuel_consumption', 'energy_per_capita'])
            if options:
                indicator = st.selectbox('Global indicator', options, format_func=label, key='global_indicator')
                observed = world.dropna(subset=[indicator])
                low, high = int(observed.year.min()), int(observed.year.max())
                span = st.slider('Global trend years', low, high, (max(low, 1990), high), key='global_span') if low<high else (low, high)
                lines(world[world.year.between(*span)], [indicator])
            else: st.info('Published World observations are absent from this dataset.')
    with right:
        with st.container(border=True):
            st.subheader('Renewable leaders')
            st.caption(f'Highest reported shares · {year}')
            if RENEW and RENEW in snapshot:
                leaders = snapshot[['country', RENEW]].dropna().nlargest(8, RENEW)
                draw(alt.Chart(leaders).mark_bar(color=PALETTE[0], cornerRadiusEnd=4).encode(
                    x=alt.X(f'{RENEW}:Q', title=unit(RENEW)), y=alt.Y('country:N', sort='-x', title=None),
                    tooltip=['country', alt.Tooltip(f'{RENEW}:Q', format='.2f')]), 340)
                st.caption(f'{snapshot[RENEW].notna().sum()} countries report {label(RENEW).lower()}. Ranking is among observed countries only.')
            else: st.info('Renewable shares unavailable.')
    a, b = st.columns(2)
    with a:
        st.subheader('Solar & wind')
        lines(world[world.year.ge(1990)], ['solar_consumption', 'wind_consumption'])
    with b:
        st.subheader('What this tells us')
        if RENEW and snapshot[RENEW].notna().any():
            s = snapshot[RENEW].dropna()
            note(f'In {year}, the median renewable share among {len(s)} reporting countries is {s.median():.1f}%. Country shares are not a population-weighted global average.')
        st.markdown('**SDG 7:** Renewable share and energy availability describe parts of the transition. They do not directly measure affordability or household access.\n\n**SDG 13:** Read emissions alongside energy demand. A growing renewable sector can coexist with growing fossil consumption.')
        st.caption('Source: Our World in Data. Historical observations may be revised across releases.')

elif page == 'Country explorer':
    st.markdown('<div class="eyebrow">COMPARE & INVESTIGATE</div>', unsafe_allow_html=True)
    st.title('Different countries. Different pathways.')
    options = existing(countries, list(INFO))
    indicator = st.selectbox('Indicator', options, format_func=title, key='explore_indicator')
    names = sorted(countries.country.unique())
    selected = st.multiselect('Countries / territories', names, default=[c for c in ['India', 'China', 'United States', 'Germany'] if c in names], key='countries')
    period = st.slider('Trend period', int(min(years)), int(max(years)), (max(1990, int(min(years))), int(max(years))), key='country_period') if len(years)>1 else (years[0], years[0])
    filtered = countries[countries.country.isin(selected) & countries.year.between(*period)]
    if selected:
        lines(filtered, [indicator], height=370)
        st.subheader(f'Same-year comparison · {year}')
        compare = snapshot[snapshot.country.isin(selected)][['country', 'year', indicator]]
        st.dataframe(compare.rename(columns={indicator: title(indicator)}), hide_index=True, width='stretch')
        st.caption('A blank value means no observation in this year; no last-known value is substituted.')
        download(filtered[['country', 'year', indicator]], 'country_comparison.csv', 'download_country')
    else: st.info('Select at least one country to show its trend.')
    st.divider(); st.subheader('Explore relationships')
    opts = existing(snapshot, ['gdp_per_capita', 'energy_per_capita', TARGET, RENEW, FOSSIL])
    if len(opts)>=2:
        a,b = st.columns(2)
        x = a.selectbox('Horizontal axis', opts, format_func=title, key='scatter_x')
        y = b.selectbox('Vertical axis', opts, index=1, format_func=title, key='scatter_y')
        pair = snapshot[['country']+list(dict.fromkeys([x,y]))].dropna()
        draw(alt.Chart(pair).mark_circle(size=65, opacity=.7, color=PALETTE[0]).encode(
            x=alt.X(f'{x}:Q', title=title(x), scale=alt.Scale(zero=False)), y=alt.Y(f'{y}:Q', title=title(y), scale=alt.Scale(zero=False)),
            tooltip=['country', alt.Tooltip(f'{x}:Q', format=',.2f'), alt.Tooltip(f'{y}:Q', format=',.2f')]).interactive())
        st.caption(f'{year} · {len(pair)} observed countries · Pearson r = {pair[x].corr(pair[y]):.3f}. Correlation does not establish causation.')

elif page == 'India transition':
    st.markdown('<div class="eyebrow">COUNTRY SPOTLIGHT / INDIA</div>', unsafe_allow_html=True)
    st.title('India’s energy transition')
    india = countries[countries.country.eq('India')]
    if india.empty: st.info('India is not present in the loaded dataset.'); st.stop()
    cols = existing(df, ['energy_per_capita', TARGET, RENEW, FOSSIL])
    if cols: metrics(india, cols, year)
    st.caption('Cards use the comparison year; charts show all available India observations since 1990.')
    recent = india[india.year.ge(1990)]
    tab1, tab2, tab3 = st.tabs(['Demand & emissions', 'Renewables & fossil fuels', 'Observed data'])
    with tab1:
        a,b = st.columns(2)
        with a: st.subheader('Energy demand'); lines(recent, ['primary_energy_consumption'])
        with b: st.subheader('Emissions per person'); lines(recent, [TARGET])
        lines(recent, [EMISSIONS])
    with tab2:
        a,b = st.columns(2)
        with a: st.subheader('Energy mix'); lines(recent, [RENEW, FOSSIL])
        with b: st.subheader('Solar & wind growth'); lines(recent, ['solar_consumption', 'wind_consumption'])
        lines(recent, ['renewables_consumption'])
        if RENEW and india[RENEW].notna().any():
            s = india.dropna(subset=[RENEW]); first,last = s.iloc[0],s.iloc[-1]
            note(f'India’s reported renewable share moved from {first[RENEW]:.2f}% in {int(first.year)} to {last[RENEW]:.2f}% in {int(last.year)}: {last[RENEW]-first[RENEW]:+.2f} percentage points. Share and absolute consumption answer different questions.')
    with tab3:
        st.dataframe(india[['year']+existing(india, list(INFO))], hide_index=True, width='stretch')
        download(india, 'india_energy.csv', 'download_india')
    st.caption('To see India’s model-estimated adoption or cluster membership, run the corresponding experiment in Machine learning. Predictions remain separate from observations.')

elif page == 'Machine learning':
    st.markdown('<div class="eyebrow">MODEL LAB</div>', unsafe_allow_html=True)
    st.title('From observations to patterns')
    st.write('Run the project’s experiments on the loaded data. Every score is calculated from the current dataset; no saved notebook scores are substituted.')
    kind = st.radio('Experiment', ['Regression', 'Classification', 'Clustering'], horizontal=True, key='experiment')
    requested_k = 0
    if kind == 'Regression':
        st.info('Predict emissions per person. Train on the first 80% of observed years since 1990 and test on later years. The sidebar comparison year does not change this experiment.')
        st.caption('Same-year predictors are assumed known. This evaluates later-year estimation, not forecasting or unseen-country generalization.')
        model_data = countries
    else:
        st.info(f'{kind} uses one row per country from {year}. Change the comparison year in the sidebar to explore another cross-section.')
        model_data = snapshot
    if kind == 'Classification':
        st.caption('Train-country quantiles define Low / Medium / High adoption. Renewable components and fossil shares are excluded from predictors. Macro F1 weights all classes equally.')
    if kind == 'Clustering':
        requested_k = st.selectbox('Number of clusters', [0]+list(range(2,10)), format_func=lambda k: 'Automatic elbow' if k==0 else str(k), key='cluster_k')
        st.caption('Standardized GDP, energy, emissions and energy-share indicators. K-Means uses all features; PCA gives a two-dimensional view.')
    signature = (digest, kind, year if kind!='Regression' else None, requested_k)
    if st.button('Run experiment', type='primary', key='run_model'):
        try:
            with st.spinner('Preparing data and fitting models…'):
                result = run_model(kind, model_data, meta, requested_k)
            st.session_state['experiment_result'] = (signature, result)
        except ValueError as exc: st.error(str(exc))
    stored = st.session_state.get('experiment_result')
    if not stored or stored[0] != signature:
        st.caption('Select Run experiment to calculate results for these settings. Results are cached for repeat visits.')
    else:
        result = stored[1]
        st.caption('Predictors: '+', '.join(label(c) for c in result['features']))
        if kind in ['Regression', 'Classification']:
            scores = result['scores']
            metric = 'RMSE' if kind=='Regression' else 'Macro F1'
            candidates = scores[~scores.Model.str.contains('baseline')]
            winner = candidates.iloc[0]
            a,b,c = st.columns(3)
            a.metric('Best requested model', winner.Model)
            b.metric(metric, f'{winner[metric]:.3f}')
            c.metric('Test observations', f'{result["test_n"]:,}')
            st.dataframe(scores, hide_index=True, width='stretch')
            download(scores, f'{kind.lower()}_scores.csv', 'download_scores')
            model = st.selectbox('Inspect model', scores.Model.tolist(), index=scores.Model.tolist().index(winner.Model), key='inspect_model')
            if kind == 'Regression':
                st.caption(f'Train: {result["train_years"][0]}–{result["train_years"][1]} ({result["train_n"]:,} rows). Test: {result["test_years"][0]}–{result["test_years"][1]}. MAE/RMSE units: {unit(TARGET)}; MSE has squared units.')
                pred = result['predictions'][model]
                a,b = st.columns(2)
                with a:
                    st.subheader('Actual vs predicted')
                    base = alt.Chart(pred).mark_circle(opacity=.35, size=25, color=PALETTE[0]).encode(x=alt.X('Observed:Q', title=f'Observed ({unit(TARGET)})'), y=alt.Y('Predicted:Q', title=f'Predicted ({unit(TARGET)})'), tooltip=['country','year','Observed','Predicted'])
                    limits = [min(pred.Observed.min(), pred.Predicted.min()), max(pred.Observed.max(), pred.Predicted.max())]
                    line = alt.Chart(pd.DataFrame({'Observed': limits, 'Predicted': limits})).mark_line(color='#617386', strokeDash=[5,4]).encode(x='Observed:Q', y='Predicted:Q')
                    draw(base+line)
                with b:
                    st.subheader('Residuals')
                    points = alt.Chart(pred).mark_circle(opacity=.35, size=25, color=PALETTE[1]).encode(x=alt.X('Predicted:Q', title=f'Predicted ({unit(TARGET)})'), y=alt.Y('Residual:Q', title=f'Observed − predicted ({unit(TARGET)})'), tooltip=['country','year','Residual'])
                    zero = alt.Chart(pd.DataFrame({'Residual':[0]})).mark_rule(strokeDash=[5,4]).encode(y='Residual:Q')
                    draw(points+zero)
                st.caption('Positive residuals mean underprediction. Compare the train/test gap and mean baseline; a high score alone does not establish reliability.')
            else:
                q1,q2 = result['thresholds']
                note(f'Low ≤ {q1:.2f}%; Medium > {q1:.2f}% and ≤ {q2:.2f}%; High > {q2:.2f}%. '+('Fixed 10/30% fallback because quantiles tied.' if result['tied'] else 'Thresholds learned only from training countries.'))
                a,b = st.columns(2)
                with a:
                    st.subheader('Confusion matrix')
                    matrix = result['matrices'][model]
                    cm = pd.DataFrame([{'Observed':LABELS[i], 'Predicted':LABELS[j], 'Count':int(matrix[i,j])} for i in range(3) for j in range(3)])
                    base = alt.Chart(cm).encode(x=alt.X('Predicted:N', sort=LABELS, axis=alt.Axis(labelAngle=-20)), y=alt.Y('Observed:N', sort=LABELS))
                    draw(base.mark_rect().encode(color=alt.Color('Count:Q', scale=alt.Scale(scheme='tealblues')), tooltip=['Observed','Predicted','Count'])+base.mark_text(fontSize=20, color='#142738').encode(text='Count:Q'))
                with b:
                    st.subheader('Class support'); st.dataframe(result['counts'], width='stretch')
                    st.caption('Diagonal counts are correct classifications. Balanced class weights compensate for uneven training classes; small test samples still limit confidence.')
                st.dataframe(result['reports'][model], width='stretch')
                pred = result['predictions'][model]
            if model in result['importances']:
                st.subheader('What the model relies on')
                imp = result['importances'][model]
                draw(alt.Chart(imp).mark_bar(color=PALETTE[0]).encode(x=alt.X('Importance:Q', title='Impurity-based importance'), y=alt.Y('Feature:N', sort='-x'), tooltip=['Feature','Importance']), 230)
                st.caption('Feature importance describes predictive reliance, not causal effects. Correlated predictors can share importance.')
            st.subheader('Country-level results')
            country_filter = st.selectbox('Results for country', ['All countries']+sorted(pred.country.unique()), key='result_country')
            shown = pred if country_filter=='All countries' else pred[pred.country.eq(country_filter)]
            st.dataframe(shown, hide_index=True, width='stretch')
            if kind=='Classification': st.caption('Training rows are in-sample estimates. Only held-out rows contribute to the reported test scores.')
            download(shown, f'{kind.lower()}_predictions.csv', 'download_predictions')
        else:
            a,b,c=st.columns(3)
            a.metric('Clusters', result['k']); b.metric('Countries', len(result['data'])); c.metric('PCA variance retained', f'{result["variance"].sum():.1%}')
            a,b=st.columns(2)
            with a:
                st.subheader('Country profiles')
                draw(alt.Chart(result['data']).mark_circle(size=90, opacity=.8).encode(
                    x=alt.X('PC1:Q', title=f'PC1 ({result["variance"][0]:.1%})'), y=alt.Y('PC2:Q', title=f'PC2 ({result["variance"][1]:.1%})'),
                    color=alt.Color('Cluster:N', scale=alt.Scale(range=PALETTE)), tooltip=['country','Cluster','PC1','PC2']).interactive())
            with b:
                st.subheader('Elbow diagnostic')
                draw(alt.Chart(result['diagnostics']).mark_line(point=True, color=PALETTE[0]).encode(x=alt.X('k:Q', title='Number of clusters', axis=alt.Axis(tickMinStep=1)), y=alt.Y('Inertia:Q', title='Within-cluster squared distance'), tooltip=['k','Inertia','Silhouette']))
            st.caption(f'Geometric elbow suggestion: {result["auto_k"]}. Cluster IDs are descriptive groups, not sustainability scores. PCA can hide separation in other dimensions.')
            with st.expander('Inertia and silhouette values'): st.dataframe(result['diagnostics'], hide_index=True)
            for cluster,row in result['profiles'].iterrows():
                st.write(f'**Cluster {cluster}:** {int(result["data"].Cluster.eq(cluster).sum())} countries. Relative high: {label(row.idxmax())} ({row.max():+.2f} standard deviations); relative low: {label(row.idxmin())} ({row.min():+.2f}).')
            st.subheader('Observed averages by cluster')
            st.dataframe(result['means'].rename(columns={c:title(c) for c in result['features']}), width='stretch')
            st.caption('Means use observed values; clustering uses median-imputed, standardized values.')
            st.subheader('Country membership')
            st.dataframe(result['data'][['country','year','Cluster']+result['features']].sort_values(['Cluster','country']), hide_index=True, width='stretch')
            download(result['data'], 'country_clusters.csv', 'download_clusters')
        st.warning('Exploratory results: missing coverage, one test split, reporting differences and accounting relationships limit generalization. Predictions and clusters are not evidence of causal policy effects.')

else:
    st.markdown('<div class="eyebrow">TRANSPARENCY & REPRODUCIBILITY</div>', unsafe_allow_html=True)
    st.title('Know the data behind the story')
    a,b,c,d = st.columns(4)
    a.metric('Source rows', f'{len(raw):,}'); b.metric('Clean rows', f'{len(df):,}')
    c.metric('Countries / territories', countries.country.nunique()); d.metric('Available columns', len(raw.columns))
    st.subheader('Cleaning audit')
    st.json(audit)
    st.caption('Exact duplicates removed; conflicting country-year keys quarantined; invalid physical values marked missing. Valid outliers remain. ISO codes separate countries/territories, including Kosovo, from aggregates and unresolved historical entities.')
    st.subheader('Coverage & missingness')
    columns = existing(df, list(INFO))
    missing = pd.DataFrame({'Indicator':[label(c) for c in columns], 'Missing (%)':countries[columns].isna().mean().to_numpy()*100}).sort_values('Missing (%)', ascending=False)
    draw(alt.Chart(missing).mark_bar(color=PALETTE[1]).encode(x=alt.X('Missing (%):Q', scale=alt.Scale(domain=[0,100])), y=alt.Y('Indicator:N', sort='-x'), tooltip=['Indicator',alt.Tooltip('Missing (%):Q',format='.1f')]), 430)
    coverage = countries.dropna(subset=meta['coverage_columns']).groupby('year').size().reset_index(name='Countries')
    draw(alt.Chart(coverage).mark_area(color=PALETTE[0], opacity=.6).encode(x=alt.X('year:Q', title='Year', axis=alt.Axis(format='d')), y='Countries:Q', tooltip=['year','Countries']), 220)
    st.caption('Joint coverage uses: '+', '.join(label(c) for c in meta['coverage_columns'])+'. Recommended year is '+str(meta['common_year'])+'.')
    with st.expander('Column names and source preview'):
        st.write(raw.columns.tolist()); st.dataframe(raw.head(20), hide_index=True)
    with st.expander('Aggregate and unresolved entities'):
        st.write(sorted(df.loc[~country_mask(df),'country'].unique()))
    st.subheader('Methodology')
    st.markdown('''- **CO₂ scope:** National fossil/industry CO₂ excludes land-use change. Electricity lifecycle GHG is a distinct fallback and is labelled everywhere.
- **Units:** TWh for primary energy; kWh/person for per-capita energy; tonnes/person for CO₂; shares in percent. GDP follows the supplied energy release’s 2011 PPP international-dollar units.
- **Supervised learning:** Median imputation, scaling and redundancy filtering are learned on training data only. Models never use country identifiers as numerical features.
- **Classification:** Country holdout comes before training quantiles. Class weights address training imbalance. Inputs omit renewable components and near-complementary fossil shares.
- **Clustering:** Common-year median imputation, standardization, K-Means, elbow and silhouette diagnostics; PCA for display only.
- **Interpretation:** No causal claims. SDG indicators here do not measure affordability, reliability or household access directly.''')
    st.markdown('[OWID Energy](https://ourworldindata.org/energy) · [Energy codebook](https://github.com/owid/energy-data/blob/master/owid-energy-codebook.csv) · [OWID CO₂ dataset](https://github.com/owid/co2-data)')
    notebook = ROOT/'Global_Energy_Sustainability_ML_Project.ipynb'
    if notebook.exists(): st.download_button('Download full project notebook', notebook.read_bytes(), notebook.name, 'application/x-ipynb+json')
    download(snapshot, f'energy_countries_{year}.csv', 'download_snapshot')

st.divider()
st.caption(f'ENERGY ATLAS  /  OWID ENERGY + OPTIONAL CO₂ DATA  /  COMPARISON YEAR {year}  /  UNIVERSITY RESEARCH PROJECT')
