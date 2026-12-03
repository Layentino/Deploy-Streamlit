import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

st.set_page_config(page_title='Dashboard Penjualan Kopi', page_icon=str(Path(__file__).parent / 'coffee-icon.svg'), layout='wide')
pio.templates.default = 'plotly_white'
pio.templates['coffee_light'] = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor='#FFFFFF', plot_bgcolor='#FFFFFF',
        font=dict(family='Inter, Arial, sans-serif', color='#342B28', size=12),
        colorway=['#A0522D', '#2A9D8F', '#E9A23B', '#8E6BBE', '#E76F51'],
        xaxis=dict(gridcolor='#F0ECE9', zerolinecolor='#E9E2DD', linecolor='#E9E2DD'),
        yaxis=dict(gridcolor='#F0ECE9', zerolinecolor='#E9E2DD', linecolor='#E9E2DD'),
        margin=dict(l=18, r=18, t=58, b=30),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
    )
)
pio.templates.default = 'plotly_white+coffee_light'

st.markdown('''
<style>
    .stApp { background: #F8F6F4; color: #302722; }
    .block-container { padding-top: 2.5rem; padding-bottom: 4rem; max-width: 1500px; }
    [data-testid="stHeader"] { background: #F8F6F4; }
    [data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #EDE7E2; }
    [data-testid="stSidebarHeader"] { padding: 0.25rem 0; height: 2.5rem; min-height: 2.5rem; margin-bottom: 0; }
    [data-testid="stSidebarUserContent"] { padding-top: 0; }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: 0; }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.7rem; }
    .sidebar-brand { display: flex; align-items: center; gap: 0.75rem; padding: 0 0 1rem; border-bottom: 1px solid #EDE7E2; }
    .sidebar-brand-mark { display: grid; place-items: center; width: 38px; height: 38px; border-radius: 10px;
        background: #A0522D; color: #fff; font-weight: 700; font-size: 1rem; }
    .sidebar-brand-title { color: #302722; font-weight: 700; font-size: 1rem; line-height: 1.2; }
    .sidebar-brand-subtitle { color: #93837A; font-size: 0.68rem; letter-spacing: 0.08em; text-transform: uppercase; margin-top: 0.15rem; }
    [data-testid="stSidebar"] h2 { font-size: 0.75rem !important; letter-spacing: 0.08em; text-transform: uppercase; color: #978980; }
    [data-testid="stSidebar"] hr { margin: 0.5rem 0; border-color: #EDE7E2; }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap: 0.15rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
        width: 100%; min-height: 44px; padding: 0.65rem 0.9rem;
        border-left: 3px solid transparent; border-radius: 0 8px 8px 0;
        color: #786B64; transition: background 0.15s ease, color 0.15s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
        color: #8C4629; background: #FAF5F1;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
        color: #8C4629; background: #F8F0EB; border-left-color: #A0522D;
        font-weight: 600;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label > div:first-child {
        position: absolute; opacity: 0; width: 1px; height: 1px; overflow: hidden;
    }
    h1, h2, h3 { letter-spacing: -0.035em; color: #2D2420; }
    h1 { font-weight: 700 !important; }
    [data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #ECE5E0; border-radius: 10px;
        padding: 1.3rem 1.35rem; min-height: 122px;
        box-shadow: 0 4px 18px rgba(72, 49, 36, 0.035);
    }
    [data-testid="stMetricLabel"] { color: #82756D; font-size: 0.83rem; }
    [data-testid="stMetricValue"] { color: #302722; font-weight: 650; letter-spacing: -0.035em; }
    [data-testid="stPlotlyChart"] {
        background: #FFFFFF; border: 1px solid #ECE5E0; border-radius: 10px;
        padding: 0.45rem; overflow: hidden;
        box-shadow: 0 4px 18px rgba(72, 49, 36, 0.035);
    }
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 0.35rem; border-bottom: 1px solid #EAE2DC;
    }
    [data-testid="stTabs"] button[data-baseweb="tab"] {
        padding: 0.85rem 1rem; color: #786B64; font-weight: 500;
    }
    [data-testid="stTabs"] button[aria-selected="true"] { color: #9A4E2E; }
    [data-testid="stBaseButton-primary"] { border-radius: 9px; }
    [data-testid="stFileUploaderDropzone"] { border: 1px dashed #D9CCC3; border-radius: 12px; }
    @media (max-width: 640px) {
        .block-container { padding-top: 1.5rem; }
        [data-testid="stMetric"] { min-height: auto; }
        [data-testid="stTabs"] button[data-baseweb="tab"] { padding: 0.75rem 0.55rem; }
    }
</style>
''', unsafe_allow_html=True)
MODELS = ['Seasonal_MA', 'Seasonal_Naive', 'SARIMA', 'Holt_Winters']
DAYS = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
PALETTE = ['#A0522D', '#2A9D8F', '#E9A23B', '#8E6BBE', '#E76F51', '#4C78A8', '#D66BA0', '#7D9B42', '#B07D62', '#577590']
MODEL_COLORS = {'actual': '#343A40', 'Seasonal_MA': '#A0522D', 'Seasonal_Naive': '#2A9D8F', 'SARIMA': '#E9A23B', 'Holt_Winters': '#8E6BBE'}


def color_map(values):
    return {value: PALETTE[i % len(PALETTE)] for i, value in enumerate(sorted(values))}


@st.cache_data
def load_data(content):
    import io
    raw = pd.read_csv(io.BytesIO(content))
    required = {'date', 'datetime', 'cash_type', 'money', 'coffee_name'}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError('Kolom wajib tidak ditemukan: ' + ', '.join(sorted(missing)))
    df = raw.copy()
    for col in ['cash_type', 'coffee_name']:
        df[col] = df[col].astype('string').str.strip().replace('', pd.NA)
    df['cash_type'] = df.cash_type.str.lower()
    df['date'] = pd.to_datetime(df.date, errors='coerce').dt.normalize()
    df['datetime'] = pd.to_datetime(df.datetime, errors='coerce')
    df['money'] = pd.to_numeric(df.money, errors='coerce')
    if df[list(required)].isna().any().any():
        raise ValueError('Kolom wajib mengandung nilai kosong atau format tanggal/angka tidak valid.')
    if (df.date != df.datetime.dt.normalize()).any():
        raise ValueError('Kolom date dan datetime mengandung tanggal yang tidak cocok.')
    if (df.money <= 0).any() or raw.duplicated().any():
        raise ValueError('Data mengandung transaksi duplikat atau nilai transaksi tidak positif.')
    return raw, df.sort_values('datetime').reset_index(drop=True)

def make_daily(df):
    daily = df.groupby('date').agg(transactions=('coffee_name', 'size'), revenue=('money', 'sum')).asfreq('D')
    daily['no_record'] = daily.transactions.isna()
    daily[['transactions', 'revenue']] = daily[['transactions', 'revenue']].fillna(0)
    return daily

def seasonal_ma(history):
    future_dates = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=7)
    values = [history[history.index.dayofweek == date.dayofweek].tail(4).mean() for date in future_dates]
    return pd.Series(values, index=future_dates, name='Prediksi transaksi')

def predict(history):
    sma = seasonal_ma(history)
    future_dates = sma.index
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sarima = SARIMAX(history, order=(1,1,1), seasonal_order=(1,1,1,7), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False).forecast(7).clip(lower=0)
        hw = ExponentialSmoothing(history, trend='add', damped_trend=True, seasonal='add', seasonal_periods=7, initialization_method='estimated').fit(optimized=True).forecast(7).clip(lower=0)
    return pd.DataFrame({'Seasonal_MA': sma, 'Seasonal_Naive': history.iloc[-7:].to_numpy(), 'SARIMA': np.asarray(sarima), 'Holt_Winters': np.asarray(hw)}, index=future_dates)

def scores(frame):
    result = []
    a = frame['actual'].to_numpy()
    for name in MODELS:
        p = frame[name].to_numpy()
        e = p-a
        nonzero = a != 0
        result.append({'Model': name, 'MAE': np.mean(np.abs(e)), 'MSE': np.mean(e**2), 'RMSE': np.sqrt(np.mean(e**2)), 'MAPE (%)': np.mean(np.abs(e[nonzero]/a[nonzero]))*100 if nonzero.any() else np.nan, 'WAPE (%)': np.abs(e).sum()/np.abs(a).sum()*100 if np.abs(a).sum() else np.nan, 'Bias': np.mean(e)})
    return pd.DataFrame(result).sort_values('MAE').reset_index(drop=True)

@st.cache_data(show_spinner=False)
def evaluate(y):
    frames = []
    for start in range(len(y)-28, len(y), 7):
        pred = predict(y.iloc[:start])
        pred['actual'] = y.iloc[start:start+7].to_numpy()
        frames.append(pred)
    backtest = pd.concat(frames)
    return backtest, scores(backtest), predict(y)

def csv_download(frame, filename, label):
    st.download_button(label, frame.to_csv(index=True).encode('utf-8-sig'), filename, 'text/csv')

st.markdown('<div style="color:#A0522D;font-size:.75rem;font-weight:700;letter-spacing:.13em;text-transform:uppercase;margin-bottom:.35rem">Coffee insights</div>', unsafe_allow_html=True)
st.title('Dashboard Penjualan & Peramalan Kopi')
st.caption('Pantau transaksi, pahami pola penjualan, dan lihat proyeksi tujuh hari ke depan.')
try:
    source = (Path(__file__).parent / 'data' / 'index_1.csv').read_bytes()
    raw, df = load_data(source)
except Exception as exc:
    st.error(f'Data tidak dapat digunakan: {exc}')
    st.stop()

with st.sidebar:
    st.markdown('''<div class="sidebar-brand"><div class="sidebar-brand-mark">C</div>
        <div><div class="sidebar-brand-title">Coffee Insights</div>
        <div class="sidebar-brand-subtitle">Penjualan &amp; peramalan</div></div></div>''', unsafe_allow_html=True)
    st.header('Menu')
    page = st.radio('Halaman', ['Eksplorasi', 'Kualitas data', 'Evaluasi & prediksi', 'Final Prediction'], label_visibility='collapsed')
    st.divider()
    st.header('Filter eksplorasi')
    dates = st.date_input('Rentang tanggal', (df.date.min().date(), df.date.max().date()), min_value=df.date.min().date(), max_value=df.date.max().date())
    products = st.multiselect('Produk', sorted(df.coffee_name.unique()), default=sorted(df.coffee_name.unique()))
    payments = st.multiselect('Metode pembayaran', sorted(df.cash_type.unique()), default=sorted(df.cash_type.unique()))
    selected_days = st.multiselect('Hari transaksi', DAYS, default=DAYS)
    selected_hours = st.slider('Jam transaksi', 0, 23, (0, 23), format='%02d:00')
if len(dates) != 2:
    st.info('Pilih tanggal awal dan akhir untuk melihat analisis.')
    st.stop()
product_colors = color_map(df.coffee_name.unique())
payment_colors = color_map(df.cash_type.unique())
filtered = df[df.date.between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1])) & df.coffee_name.isin(products) & df.cash_type.isin(payments) & df.datetime.dt.dayofweek.isin([DAYS.index(day) for day in selected_days]) & df.datetime.dt.hour.between(*selected_hours)]
if filtered.empty and page == 'Eksplorasi':
    st.warning('Tidak ada transaksi untuk filter ini. Ubah pilihan di sidebar.')
    st.stop()


if page == 'Eksplorasi':
    daily_filtered = make_daily(filtered).reindex(pd.date_range(dates[0], dates[1], freq='D'), fill_value=0)
    cols = st.columns(4)
    cols[0].metric('Transaksi', f'{len(filtered):,}')
    cols[1].metric('Total pendapatan', f'{filtered.money.sum():,.2f}')
    cols[2].metric('Rata-rata transaksi / hari', f'{len(filtered)/len(daily_filtered):.2f}')
    cols[3].metric('Rata-rata nilai transaksi', f'{filtered.money.mean():,.2f}')
    st.caption('Satuan pendapatan mengikuti data sumber. Hari tanpa transaksi pada pilihan filter, termasuk hari yang tidak dipilih, dihitung sebagai nol.')
    st.subheader('Tren penjualan')
    controls = st.columns(3)
    with controls[0]:
        measure = st.radio('Ukuran', ['transactions', 'revenue'], format_func=lambda x: 'Transaksi' if x == 'transactions' else 'Pendapatan', horizontal=True)
    with controls[1]:
        frequency = st.selectbox('Tampilan waktu', ['Harian', 'Mingguan', 'Bulanan'])
    with controls[2]:
        grouping = st.selectbox('Bandingkan berdasarkan', ['Total', 'Produk', 'Metode pembayaran'])
    freq = {'Harian': 'D', 'Mingguan': 'W', 'Bulanan': 'MS'}[frequency]
    value_label = 'Transaksi' if measure == 'transactions' else 'Pendapatan'
    group_col = {'Produk': 'coffee_name', 'Metode pembayaran': 'cash_type'}.get(grouping)
    if group_col:
        trend = filtered.groupby([pd.Grouper(key='date', freq=freq), group_col]).agg(Transaksi=('coffee_name', 'size'), Pendapatan=('money', 'sum')).reset_index()
        # Isi periode tanpa transaksi agar setiap garis tetap tersambung secara akurat.
        periods = pd.date_range(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]), freq='D').to_period({'D': 'D', 'W': 'W-SUN', 'MS': 'M'}[freq]).unique()
        period_dates = periods.end_time.normalize() if freq == 'W' else periods.start_time.normalize()
        index = pd.MultiIndex.from_product([period_dates, sorted(filtered[group_col].unique())], names=['date', group_col])
        trend = trend.set_index(['date', group_col]).reindex(index, fill_value=0).reset_index()
        chart = px.line(trend, x='date', y=value_label, color=group_col, markers=True,
                        color_discrete_map=product_colors if group_col == 'coffee_name' else payment_colors,
                        labels={'date': 'Tanggal', group_col: grouping})
    else:
        trend = daily_filtered.resample(freq)[measure].sum().rename_axis('Tanggal').reset_index(name=value_label)
        chart = px.line(trend, x='Tanggal', y=value_label, markers=True, color_discrete_sequence=[PALETTE[0]])
    chart.update_layout(hovermode='x unified', legend_title_text=grouping if group_col else None)
    st.plotly_chart(chart, use_container_width=True, theme=None)
    st.caption('Arahkan kursor untuk melihat detail; klik legenda untuk menyembunyikan atau menampilkan seri, dan gunakan alat grafik untuk zoom.')
    a,b = st.columns(2)
    with a:
        counts = filtered.coffee_name.value_counts().rename_axis('Produk').reset_index(name='Transaksi')
        top_n = st.slider('Jumlah produk ditampilkan', 1, len(counts), min(10, len(counts))) if len(counts) > 1 else 1
        counts = counts.head(top_n)
        product_chart = px.bar(counts, x='Transaksi', y='Produk', color='Produk', orientation='h', title='Transaksi per produk', color_discrete_map=product_colors)
        product_chart.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(product_chart, use_container_width=True, theme=None)
        hours = filtered.datetime.dt.hour.value_counts().sort_index().rename_axis('Jam').reset_index(name='Transaksi')
        st.plotly_chart(px.bar(hours, x='Jam', y='Transaksi', title='Transaksi berdasarkan jam', color_discrete_sequence=[PALETTE[1]]), use_container_width=True, theme=None)
    with b:
        pay = filtered.cash_type.value_counts().rename_axis('Pembayaran').reset_index(name='Transaksi')
        st.plotly_chart(px.pie(pay, names='Pembayaran', values='Transaksi', title='Metode pembayaran', hole=.45, color='Pembayaran', color_discrete_map=payment_colors), use_container_width=True, theme=None)
        weekdays = daily_filtered.groupby(daily_filtered.index.dayofweek).transactions.mean().reindex(range(7), fill_value=0)
        st.plotly_chart(px.bar(x=DAYS, y=weekdays.values, color=DAYS, color_discrete_sequence=PALETTE, labels={'x':'Hari', 'y':'Rata-rata transaksi', 'color':'Hari'}, title='Rata-rata transaksi per hari'), use_container_width=True, theme=None)
    with st.expander('Lihat transaksi terfilter'):
        st.dataframe(filtered, use_container_width=True)
        csv_download(filtered, 'transaksi_terfilter.csv', 'Unduh CSV transaksi')
if page == 'Kualitas data':
    st.caption('Audit menggunakan seluruh data sumber, tanpa filter eksplorasi.')
    full_daily = make_daily(df)
    q1, q3 = df.money.quantile([.25, .75]); iqr = q3-q1
    flags = ~df.money.between(q1-1.5*iqr, q3+1.5*iqr)
    cols = st.columns(4)
    cols[0].metric('Baris', f'{len(raw):,}')
    cols[1].metric('Duplikat', int(raw.duplicated().sum()))
    cols[2].metric('Tanggal tanpa catatan', int(full_daily.no_record.sum()))
    cols[3].metric('Nilai ditandai IQR', int(flags.sum()))
    st.write('Nilai IQR dapat mencerminkan perbedaan harga antarproduk, bukan selalu kesalahan data.')
    st.dataframe(raw.isna().sum().rename('Nilai kosong').to_frame(), use_container_width=True)
    with st.expander('Tanggal tanpa catatan dan transaksi yang ditandai IQR'):
        st.write(full_daily.index[full_daily.no_record].strftime('%Y-%m-%d').tolist())
        st.dataframe(df.loc[flags, ['date','coffee_name','money']], use_container_width=True)
if page == 'Evaluasi & prediksi':
    st.info('Model menggunakan seluruh data sumber, terlepas dari filter eksplorasi. Tanggal tanpa catatan diisi nol; ini adalah asumsi, bukan bukti mesin beroperasi.')
    y = make_daily(df).transactions.astype(float)
    if len(y) < 84:
        st.warning('Minimal 84 hari kalender diperlukan untuk evaluasi 28 hari dan riwayat pelatihan yang memadai.')
    elif st.button('Jalankan evaluasi dan prediksi', type='primary') or st.session_state.get('run_forecast', False):
        st.session_state['run_forecast'] = True
        try:
            with st.spinner('Menghitung empat model dan rolling backtest; proses ini dapat memakan waktu beberapa saat...'):
                backtest, metrics, future = evaluate(y)
            best = metrics.iloc[0]['Model']
            c1,c2,c3 = st.columns(3)
            c1.metric('Model terbaik berdasarkan MAE', best)
            c2.metric('MAE backtest', f"{metrics.iloc[0]['MAE']:.2f} transaksi/hari")
            c3.metric('Prediksi 7 hari', f'{future[best].sum():.1f} transaksi')
            st.subheader('Evaluasi 28 hari terakhir')
            st.caption('Rolling origin: empat fold, masing-masing meramalkan 7 hari. MAPE mengabaikan hari aktual bernilai nol.')
            st.dataframe(metrics.style.format({c:'{:.3f}' for c in metrics.columns if c != 'Model'}, na_rep='—'), use_container_width=True, hide_index=True)
            selected_models = st.multiselect('Model yang ditampilkan pada grafik', MODELS, default=MODELS)
            st.plotly_chart(px.line(backtest.reset_index(names='Tanggal'), x='Tanggal', y=['actual']+selected_models, markers=True, color_discrete_map=MODEL_COLORS, labels={'value':'Transaksi', 'variable':'Seri'}), use_container_width=True, theme=None)
            csv_download(backtest, 'backtest_4_model.csv', 'Unduh hasil backtest')
            st.subheader('Prediksi tujuh hari setelah data terakhir')
            if selected_models:
                st.plotly_chart(px.bar(future.reset_index(names='Tanggal'), x='Tanggal', y=selected_models, barmode='group', color_discrete_map=MODEL_COLORS, labels={'value':'Prediksi transaksi', 'variable':'Model'}), use_container_width=True, theme=None)
            else:
                st.info('Pilih setidaknya satu model untuk melihat grafik prediksi.')
            st.dataframe(future.style.format('{:.2f}'), use_container_width=True)
            csv_download(future, 'prediksi_7_hari.csv', 'Unduh prediksi')
            st.subheader('Alokasi indikatif per produk')
            recent = df[df.date >= y.index[-1] - pd.Timedelta(days=27)]
            shares = recent.coffee_name.value_counts(normalize=True)
            allocation = pd.DataFrame(np.outer(future[best], shares), index=future.index, columns=shares.index)
            st.caption(f'Menggunakan {best} dan proporsi produk dalam 28 hari terakhir. Angka adalah perkiraan transaksi, bukan jumlah bahan baku atau stok fisik.')
            st.dataframe(allocation.style.format('{:.1f}'), use_container_width=True)
            csv_download(allocation, 'alokasi_produk.csv', 'Unduh alokasi produk')
        except Exception as exc:
            st.error(f'Model tidak dapat dihitung untuk dataset ini: {exc}')

if page == 'Final Prediction':
    st.subheader('Final Prediction — Seasonal Moving Average')
    st.caption('Prediksi tujuh hari setelah tanggal terakhir dalam seluruh data sumber. Setiap prediksi adalah rata-rata transaksi pada hari yang sama selama empat minggu terakhir.')
    final_daily = make_daily(df)
    final_y = final_daily.transactions.astype(float)
    if len(final_y) < 28:
        st.warning('Minimal 28 hari kalender diperlukan untuk menghitung Seasonal Moving Average empat minggu.')
    else:
        final_pred = seasonal_ma(final_y)
        final_pred.index.name = 'Tanggal'
        final_recent = df[df.date >= final_y.index[-1] - pd.Timedelta(days=27)]
        final_shares = final_recent.coffee_name.value_counts(normalize=True)
        final_allocation = pd.DataFrame(np.outer(final_pred, final_shares), index=final_pred.index, columns=final_shares.index)
        c1, c2, c3 = st.columns(3)
        c1.metric('Total prediksi 7 hari', f'{final_pred.sum():.1f} transaksi')
        c2.metric('Rata-rata per hari', f'{final_pred.mean():.1f} transaksi')
        c3.metric('Hari dengan prediksi tertinggi', final_pred.idxmax().strftime('%d %b %Y'), f'{final_pred.max():.1f} transaksi')
        st.info('Perhitungan menggunakan seluruh data sumber, bukan filter eksplorasi. Hari tanpa catatan diasumsikan nol.')
        st.plotly_chart(px.bar(final_pred.reset_index(), x='Tanggal', y='Prediksi transaksi', text_auto='.1f', title='Prediksi transaksi harian', color_discrete_sequence=[PALETTE[0]]), use_container_width=True, theme=None)
        st.dataframe(final_pred.to_frame().style.format('{:.2f}'), use_container_width=True)
        csv_download(final_pred.to_frame(), 'final_prediction_seasonal_ma.csv', 'Unduh final prediction')
        st.subheader('Alokasi indikatif per produk')
        st.caption('Berdasarkan proporsi produk selama 28 hari terakhir. Angka menunjukkan perkiraan transaksi, bukan stok fisik atau kebutuhan bahan baku.')
        st.dataframe(final_allocation.style.format('{:.1f}'), use_container_width=True)
        csv_download(final_allocation, 'final_alokasi_seasonal_ma.csv', 'Unduh alokasi Seasonal MA')
