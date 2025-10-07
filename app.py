"""
Spatio-Temporal Remote Sensing Analysis Tool (Streamlit single-file app)
Filename: app.py

This version fixes AOI shapefile/geojson handling and NDVI/LST/TVDI detection and export.
It auto-detects index type from filename (NDVI, LST, TVDI), computes zonal means per AOI
and exports a combined table with separate columns for each indicator.
"""

import streamlit as st
import rasterio
from rasterio.mask import mask
import geopandas as gpd
import pandas as pd
import numpy as np
import io
import zipfile
import re
from shapely.geometry import mapping
import plotly.express as px
from datetime import datetime
import os
import tempfile

st.set_page_config(page_title="Spatio-Temporal RS Tool", layout="wide")
st.title("Tool Phân tích Dữ liệu Không gian - Thời gian (NDVI / LST / TVDI)")

# ============== Global UI styling (CSS) ==============
st.markdown(
    """
    <style>
    .section-title {font-size:1.15rem;font-weight:600;margin-top:1.4rem;margin-bottom:0.4rem;color:#1f4e79;}
    .small-note {font-size:0.8rem;color:#555;margin-top:0.25rem;}
    .metric-card {background:#f9fafb;border:1px solid #e5e7eb;border-radius:8px;padding:0.75rem 0.9rem;margin-bottom:0.6rem;}
    .metric-card h3 {font-size:0.9rem;margin:0 0 0.25rem 0;color:#334155;}
    .metric-value {font-size:1.15rem;font-weight:600;color:#0369a1;}
    .stProgress > div > div {background:linear-gradient(90deg,#2563eb,#0ea5e9);}
    .highlight-box {background:#eef6ff;border-left:4px solid #3b82f6;padding:0.6rem 0.75rem;margin:0.75rem 0;border-radius:4px;}
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown("""
**Hướng dẫn ngắn:**
- Upload một hoặc nhiều file GeoTIFF (mỗi file là một chỉ số tại một thời điểm: tên file nên chứa chỉ số và ngày, ví dụ NDVI_20220101.tif hoặc LST-2022-01-01.tif).
- Upload AOI (GeoJSON hoặc Shapefile nén .zip).
- Nếu dùng multispectral GeoTIFF để tính NDVI, chọn band RED/NIR. Nếu các file đã là NDVI/LST/TVDI thì tích `Tôi đã có file NDVI`.
- Sau khi xử lý, xem time-series, tải bảng Excel/CSV.
""")

# Sidebar inputs
with st.sidebar:
    st.header("1. Dữ liệu nguồn")
    uploaded_tifs = st.file_uploader("Upload GeoTIFF files (multiple)", type=['tif','tiff'], accept_multiple_files=True)
    uploaded_aoi = st.file_uploader("Upload AOI (GeoJSON) or Shapefile (.zip)", type=['geojson','json','zip'])
    st.markdown("---")
    st.header("2. NDVI settings (if using multispectral images)")
    use_precomputed = st.checkbox("Tôi đã có file NDVI/LST/TVDI (mỗi GeoTIFF là 1 chỉ số)", value=True)
    red_band = st.number_input("RED band index (1-based)", min_value=1, value=4)
    nir_band = st.number_input("NIR band index (1-based)", min_value=1, value=5)
    st.markdown("---")
    st.header("3. Output")
    export_csv = st.checkbox("Cho phép xuất CSV/Excel", value=True)
    st.markdown("Project: TP.HCM NDVI/LST/TVDI analysis")

# ================== Helper functions ==================

def extract_date_from_filename(name):
    if not name:
        return None
    m = re.search(r'(\d{4}[-_]?\d{2}[-_]?\d{2})', name)
    if m:
        s = m.group(1).replace('_', '-')
        try:
            if '-' in s:
                return datetime.fromisoformat(s).date()
            else:
                return datetime.strptime(s, '%Y%m%d').date()
        except Exception:
            return None
    return None

def detect_index_from_name(name):
    ln = name.lower()
    if 'ndvi' in ln:
        return 'NDVI'
    if 'tvdi' in ln:
        return 'TVDI'
    if any(k in ln for k in ['lst', 'bt', 'ts', 'temp', 'temperature']):
        return 'LST'
    return 'INDEX'

def read_shapefile_zip(bytes_io):
    z = zipfile.ZipFile(io.BytesIO(bytes_io))
    names = z.namelist()
    shp_files = [n for n in names if n.lower().endswith('.shp')]
    if not shp_files:
        raise ValueError('Zip không chứa file .shp')
    tmpdir = tempfile.mkdtemp()
    z.extractall(tmpdir)
    shp_path = None
    for n in names:
        if n.lower().endswith('.shp'):
            shp_path = os.path.join(tmpdir, n)
            break
    gdf = gpd.read_file(shp_path)
    return gdf

def load_aoi(uploaded_aoi):
    if uploaded_aoi is None:
        return None
    name = uploaded_aoi.name.lower()
    if name.endswith('.geojson') or name.endswith('.json'):
        gdf = gpd.read_file(uploaded_aoi)
        return gdf
    elif name.endswith('.zip'):
        data = uploaded_aoi.read()
        gdf = read_shapefile_zip(data)
        return gdf
    else:
        raise ValueError('Định dạng AOI không hỗ trợ (chỉ geojson hoặc zip shapefile).')

def compute_mean_from_src(src, geom, band_index=1):
    try:
        out_image, out_transform = mask(src, [mapping(geom)], crop=True)
    except Exception:
        return None
    try:
        band = out_image[int(band_index)-1]
    except Exception:
        if out_image.ndim == 3:
            band = out_image[0]
        else:
            band = out_image
    arr = np.array(band, dtype='float32')
    arr = np.where(np.isfinite(arr), arr, np.nan)
    if arr.size == 0:
        return None
    m = np.nanmean(arr)
    return float(m) if np.isfinite(m) else None

def compute_ndvi_from_src(src, geom, red_index, nir_index):
    try:
        out_image, out_transform = mask(src, [mapping(geom)], crop=True)
    except Exception:
        return None
    try:
        red = out_image[int(red_index)-1].astype('float32')
        nir = out_image[int(nir_index)-1].astype('float32')
    except Exception:
        return None
    np.seterr(divide='ignore', invalid='ignore')
    ndvi = (nir - red) / (nir + red)
    ndvi = np.where(np.isfinite(ndvi), ndvi, np.nan)
    return float(np.nanmean(ndvi)) if np.isfinite(np.nanmean(ndvi)) else None

def zonal_mean_from_precomputed(src, geom):
    return compute_mean_from_src(src, geom, band_index=1)

# ================== Main UI: Load AOI ==================

aoi_gdf = None
if uploaded_aoi is not None:
    try:
        aoi_gdf = load_aoi(uploaded_aoi)
        if aoi_gdf is None or aoi_gdf.empty:
            st.error('AOI rỗng hoặc không đọc được.')
        else:
            st.success(f'AOI loaded with {len(aoi_gdf)} feature(s)')
            st.write('Thông tin AOI (first 5 rows):')
            st.dataframe(aoi_gdf.head())
            try:
                centroids = aoi_gdf.to_crs(epsg=4326).geometry.centroid
                df_pts = pd.DataFrame({'lat':[p.y for p in centroids], 'lon':[p.x for p in centroids]})
                st.map(df_pts)
            except Exception as e:
                st.warning(f'Không thể hiển thị bản đồ centroid: {e}')
    except Exception as e:
        st.error(f'Lỗi khi đọc AOI: {e}')
else:
    st.info('Chưa upload AOI. Bạn có thể upload shapefile zip hoặc GeoJSON.')

# ================== Process uploaded rasters ==================

if uploaded_tifs:
    st.sidebar.markdown('**Danh sách file GeoTIFF đã upload:**')
    for f in uploaded_tifs:
        st.sidebar.write(f.name)
    process_button = st.sidebar.button('Chạy phân tích cho các file đã upload')

    if process_button:
        if aoi_gdf is None:
            st.error('Vui lòng upload AOI trước khi chạy phân tích.')
        else:
            results = []
            total = len(uploaded_tifs)
            progress = st.progress(0)
            for i, tif in enumerate(uploaded_tifs):
                try:
                    idx_name = detect_index_from_name(tif.name)
                    date = extract_date_from_filename(tif.name)
                    bytesio = io.BytesIO(tif.read())
                    src = rasterio.open(bytesio)
                    raster_crs = src.crs
                    try:
                        aoi_reproj = aoi_gdf.to_crs(raster_crs)
                    except Exception:
                        aoi_reproj = aoi_gdf
                    for idx, row in aoi_reproj.iterrows():
                        geom = row.geometry
                        if use_precomputed:
                            mean_val = zonal_mean_from_precomputed(src, geom)
                        else:
                            mean_val = compute_ndvi_from_src(src, geom, int(red_band), int(nir_band))
                        aoi_id = None
                        for key in ['id','ID','Id','name','NAME','ten','TEN']:
                            if key in row:
                                aoi_id = row[key]
                                break
                        if aoi_id is None:
                            aoi_id = idx
                        row_dict = {'file': tif.name, 'date': date.isoformat() if date else None, 'aoi_index': idx, 'aoi_id': aoi_id}
                        colname = f'mean_{idx_name}'
                        row_dict[colname] = mean_val
                        results.append(row_dict)
                    src.close()
                except Exception as e:
                    st.warning(f'Không thể xử lý {tif.name}: {e}')
                progress.progress(int((i+1)/total*100))

            df = pd.DataFrame(results)
            if df.empty:
                st.error('Không có kết quả. Kiểm tra lại đầu vào.')
            else:
                df['date_parsed'] = pd.to_datetime(df['date'], errors='coerce')
                df_combined = df.groupby(['file','date_parsed','aoi_index','aoi_id']).first().reset_index()
                st.success('Hoàn thành xử lý. Hiển thị kết quả.')
                st.markdown('<div class="section-title">Bảng kết quả tổng hợp</div>', unsafe_allow_html=True)
                st.dataframe(df_combined, use_container_width=True)

                # ===== Summary metrics (overall mean for indicators) =====
                indicator_list = ['NDVI','LST','TVDI']
                metric_cols_present = [f'mean_{i}' for i in indicator_list if f'mean_{i}' in df_combined.columns]
                if metric_cols_present:
                    c_cols = st.columns(len(metric_cols_present))
                    for col_idx, mcol in enumerate(metric_cols_present):
                        mean_val = df_combined[mcol].mean(skipna=True)
                        with c_cols[col_idx]:
                            st.markdown(
                                f"<div class='metric-card'><h3>{mcol.replace('mean_','')}</h3><div class='metric-value'>{mean_val:.4f if mean_val==mean_val else 'NaN'}</div></div>",
                                unsafe_allow_html=True
                            )

                # ===== Filters (AOI multiselect + date range) =====
                st.markdown('<div class="section-title">Lọc & trực quan hoá</div>', unsafe_allow_html=True)
                all_aois = sorted(df_combined['aoi_id'].astype(str).unique().tolist())
                default_sel = all_aois if len(all_aois) <= 20 else all_aois[:20]
                selected_aois = st.multiselect('Chọn AOI hiển thị (tối đa 20 được load mặc định)', all_aois, default=default_sel)

                # Date range filter if any valid date
                valid_dates = df_combined['date_parsed'].dropna()
                date_range = None
                if not valid_dates.empty:
                    min_d = valid_dates.min()
                    max_d = valid_dates.max()
                    if min_d != max_d:
                        date_range = st.slider('Chọn khoảng thời gian', min_value=min_d, max_value=max_d, value=(min_d, max_d))

                available_inds = [c.replace('mean_','') for c in df_combined.columns if c.startswith('mean_')]
                if available_inds:
                    sel_ind = st.selectbox('Chọn chỉ số để vẽ time-series', options=available_inds, index=0)
                    col = f'mean_{sel_ind}'
                    plot_df = df_combined[['aoi_id','date_parsed',col]].dropna(subset=[col]).copy()
                    # Apply filters
                    if selected_aois:
                        plot_df = plot_df[plot_df['aoi_id'].astype(str).isin(selected_aois)]
                    if date_range and 'date_parsed' in plot_df:
                        plot_df = plot_df[(plot_df['date_parsed'] >= date_range[0]) & (plot_df['date_parsed'] <= date_range[1])]
                    plot_df = plot_df.sort_values('date_parsed')
                    plot_df.rename(columns={col:'value'}, inplace=True)
                    if not plot_df.empty:
                        fig = px.line(
                            plot_df,
                            x='date_parsed',
                            y='value',
                            color='aoi_id',
                            markers=True,
                            title=f'Time-series {sel_ind}'
                        )
                        fig.update_layout(legend=dict(orientation='h', y=-0.25))
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info('Không có dữ liệu sau khi áp dụng bộ lọc.')

# =========================================================
# NEW SECTION: Excel-based Analysis (NDVI/LST/TVDI data)
# =========================================================
st.markdown('---')
st.header('Phân tích dữ liệu từ file Excel (.xls, .xlsx)')

uploaded_excel = st.file_uploader("Upload file Excel chứa dữ liệu chỉ số (NDVI, LST, TVDI, ...) - .xls hoặc .xlsx", type=["xls", "xlsx"])

if uploaded_excel:
    try:
        fname = uploaded_excel.name.lower()
        if fname.endswith('.xls'):
            df_excel = pd.read_excel(uploaded_excel, engine='xlrd')
        else:
            df_excel = pd.read_excel(uploaded_excel, engine='openpyxl')

        st.success(f"Đã đọc file: {uploaded_excel.name} ({len(df_excel)} dòng)")
        st.dataframe(df_excel.head())

        numeric_cols = df_excel.select_dtypes(include=[np.number]).columns.tolist()
        all_cols = df_excel.columns.tolist()

        st.subheader("Cách hiển thị dữ liệu trên bản đồ")
        st.write("Nếu file Excel có cột Lat/Lon hoặc POINT_X/POINT_Y, chọn trực tiếp.")

        has_latlon = any(c.lower() in ['lat','latitude','y','point_y'] for c in all_cols) and any(c.lower() in ['lon','lng','longitude','x','point_x'] for c in all_cols)

        if has_latlon:
            lat_candidates = [c for c in all_cols if c.lower() in ['lat','latitude','y','point_y']]
            lon_candidates = [c for c in all_cols if c.lower() in ['lon','lng','longitude','x','point_x']]
            lat_col = st.selectbox("Chọn cột vĩ độ", options=lat_candidates)
            lon_col = st.selectbox("Chọn cột kinh độ", options=lon_candidates)
            st.success(f"Đã nhận diện cột tọa độ: {lat_col}, {lon_col}")
        else:
            st.info("Không tìm thấy cột tọa độ.")
            lat_col = lon_col = None

        if numeric_cols:
            value_col = st.selectbox("Chọn chỉ số để hiển thị", options=numeric_cols)
            if lat_col and lon_col:
                df_excel[lat_col] = pd.to_numeric(df_excel[lat_col], errors='coerce')
                df_excel[lon_col] = pd.to_numeric(df_excel[lon_col], errors='coerce')

                st.subheader("🗺️ Bản đồ phân bố (từ tọa độ trong Excel)")
                fig_map = px.scatter_mapbox(df_excel.dropna(subset=[lat_col, lon_col]),
                                            lat=lat_col, lon=lon_col,
                                            color=value_col, size=value_col,
                                            color_continuous_scale="Viridis", zoom=8, height=550)
                fig_map.update_layout(mapbox_style="open-street-map")
                st.plotly_chart(fig_map, use_container_width=True)

                # --- NEW: Biểu đồ đường cho từng chỉ số riêng biệt ---
                st.subheader("📈 Biểu đồ đường cho từng chỉ số riêng biệt")
                metric_choice = st.selectbox("Chọn chỉ số cần xem biểu đồ:", numeric_cols)
                try:
                    fig_line = px.line(df_excel, y=metric_choice, title=f"Biểu đồ đường - {metric_choice}", markers=True)
                    st.plotly_chart(fig_line, use_container_width=True)
                except Exception as e:
                    st.warning(f"Lỗi khi vẽ biểu đồ: {e}")

        else:
            st.warning("Không có cột số trong Excel.")

    except Exception as e:
        st.error(f"Lỗi khi đọc hoặc xử lý file Excel: {e}")

# ================== Footer ==================
st.markdown('---')
st.header('Gợi ý: Tính LST và TVDI trên Google Earth Engine (GEE)')
st.markdown("""
LST (Land Surface Temperature) và TVDI (Temperature Vegetation Dryness Index) thường tính trên GEE bằng cách:
- Lấy ảnh nhiệt (Thermal) từ Landsat / MODIS, chuyển sang nhiệt độ.
- Tính NDVI từ band NIR/RED.
- Tính TVDI = (Ts - Ts_min) / (Ts_max - Ts_min).

Bạn có thể export GeoTIFFs NDVI/LST/TVDI và dùng công cụ này để phân tích/visualize theo AOI.
""")
