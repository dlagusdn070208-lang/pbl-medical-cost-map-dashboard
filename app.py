import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import urllib.request
import json

# ==============================================================================
# [구역 1] 페이지 기본 설정 (맨 처음 실행)
# ==============================================================================
st.set_page_config(
    page_title="의료비지도 - 지역별 의료비 지출 격차 대시보드",
    page_icon="🏥",
    layout="wide"
)

# 첨부 시안과 유사한 깔끔한 카드형 UI 스타일 적용
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1.5rem; }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #dce3ec;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# [구역 2] 데이터 및 대한민국 17개 시도 지도(GeoJSON) 로드 (@st.cache_data)
# ==============================================================================
@st.cache_data
def load_geojson():
    """대한민국 17개 시도 경계 GeoJSON 데이터를 불러오는 함수"""
    url = "https://raw.githubusercontent.com/southkorea/southkorea-maps/master/kostat/2018/json/skorea-provinces-2018-geo.json"
    with urllib.request.urlopen(url) as response:
        return json.loads(response.read().decode("utf-8"))

@st.cache_data
def load_data(file_path: str = "merged.csv") -> pd.DataFrame:
    """merged.csv를 읽고 시도 매핑 및 파생변수를 생성하는 함수"""
    df = pd.read_csv(file_path, encoding="utf-8-sig")

    rename_map = {
        "진료실인원수": "진료실인원",
        "요양기관수": "병의원수",
        "주민등록인구_계": "인구"
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # 만약 merged.csv에 '시도' 열이 없다면 원본파일/시군구 정보로 17개 시도 매핑 보완
    if "시도" not in df.columns:
        # 시군구별 소속 시도 사전 매핑 (공통 구 이름 처리를 위해 순서 기반 또는 매핑 적용)
        sido_list_252 = (
            ["서울특별시"] * 25 + ["인천광역시"] * 10 + ["경기도"] * 42 + ["강원특별자치도"] * 18 +
            ["대전광역시"] * 5 + ["충청북도"] * 14 + ["충청남도"] * 16 + ["세종특별자치시"] * 1 +
            ["광주광역시"] * 5 + ["전북특별자치도"] * 15 + ["전라남도"] * 22 + ["제주특별자치도"] * 2 +
            ["부산광역시"] * 16 + ["대구광역시"] * 9 + ["울산광역시"] * 5 + ["경상북도"] * 24 + ["경상남도"] * 23
        )
        # 252개 시군구 단위로 반복되는 구조(1008행 = 252 * 4)인 경우 자동 매핑
        if len(df) % 252 == 0:
            repeat_cnt = len(df) // 252
            df["시도"] = sido_list_252 * repeat_cnt
        else:
            df["시도"] = "전국"

    # 표준 17개 시도 명칭 통일 (GeoJSON의 properties.name과 정확히 일치시킴)
    sido_normalize = {
        "서울": "서울특별시", "부산": "부산광역시", "대구": "대구광역시", "인천": "인천광역시",
        "광주": "광주광역시", "대전": "대전광역시", "울산": "울산광역시", "세종": "세종특별자치시",
        "경기": "경기도", "강원": "강원특별자치도", "강원도": "강원특별자치도",
        "충북": "충청북도", "충남": "충청남도",
        "전북": "전북특별자치도", "전라북도": "전북특별자치도", "전남": "전라남도",
        "경북": "경상북도", "경남": "경상남도", "제주": "제주특별자치도", "제주도": "제주특별자치도"
    }
    df["시도"] = df["시도"].replace(sido_normalize)

    # 핵심 파생변수 계산
    df["1인당_의료비_지출"] = np.where(df["진료실인원"] > 0, (df["진료비_천원"] * 1000) / df["진료실인원"], 0.0)
    df["1인당_본인부담금"] = np.where(df["진료실인원"] > 0, ((df["진료비_천원"] - df["급여비_천원"]) * 1000) / df["진료실인원"], 0.0)
    df["인구1만명당_병의원수"] = np.where(df["인구"] > 0, (df["병의원수"] / df["인구"]) * 10000, 0.0)

    return df

# ==============================================================================
# [구역 3] 필터링, KPI, 차트 및 지도 생성 함수
# ==============================================================================
def filter_data(df: pd.DataFrame, sido_val: str = "전체", group_val: str = "전체", min_patients: int = 1000) -> pd.DataFrame:
    """사이드바 또는 지도 클릭으로 선택된 조건대로 행을 필터링"""
    if df is None or df.empty:
        return pd.DataFrame()
    data = df.copy()

    if sido_val and sido_val != "전체" and "시도" in data.columns:
        data = data[data["시도"] == sido_val]

    if group_val and group_val != "전체":
        if "연령대" in data.columns:
            data = data[data["연령대"] == group_val]
        elif "보장구분" in data.columns:
            data = data[data["보장구분"] == group_val]

    if "진료실인원" in data.columns and min_patients is not None:
        data = data[data["진료실인원"] >= min_patients]

    return data.reset_index(drop=True)

def kpi(df: pd.DataFrame) -> tuple:
    """핵심 지표 3개(1인당 의료비 지출, 1인당 본인부담금, 지역 격차 배수) 반환"""
    if df is None or df.empty or df["진료실인원"].sum() <= 0:
        return (0.0, 0.0, 0.0)
    tot_p = df["진료실인원"].sum()
    tot_c = df["진료비_천원"].sum()
    tot_b = df["급여비_천원"].sum()

    exp = (tot_c / tot_p) * 1000
    oop = ((tot_c - tot_b) / tot_p) * 1000
    valid = df.loc[df["1인당_의료비_지출"] > 0, "1인당_의료비_지출"]
    gap = (valid.max() / valid.min()) if len(valid) >= 2 and valid.min() > 0 else (1.0 if len(valid) == 1 else 0.0)
    return (round(float(exp), 0), round(float(oop), 0), round(float(gap), 2))

def make_korea_map(df_all_sido: pd.DataFrame, geojson_data: dict, selected_sido: str) -> go.Figure:
    """시안 중앙 좌측: 클릭 가능한 대한민국 17개 시도 단계구분도(Choropleth) 생성"""
    sido_agg = df_all_sido.groupby("시도", as_index=False).agg(
        진료비_합=("진료비_천원", "sum"),
        진료실인원_합=("진료실인원", "sum")
    )
    sido_agg["1인당_의료비_지출"] = np.where(
        sido_agg["진료실인원_합"] > 0,
        (sido_agg["진료비_합"] * 1000) / sido_agg["진료실인원_합"],
        0
    )

    # 시안의 블루-레드 발산형 컬러 스케일 적용 (평균 대비 높으면 붉은색, 낮으면 푸른색)
    fig = px.choropleth(
        sido_agg,
        geojson=geojson_data,
        locations="시도",
        featureidkey="properties.name",
        color="1인당_의료비_지출",
        color_continuous_scale="RdBu_r",
        hover_name="시도",
        hover_data={"시도": False, "1인당_의료비_지출": ":,.0f"},
        labels={"1인당_의료비_지출": "1인당 의료비(원)"}
    )
    fig.update_geos(
        fitbounds="locations",
        visible=False,
        bgcolor="rgba(0,0,0,0)"
    )
    fig.update_layout(
        title=f"🗺️ 지역 선택 지도 (현재: {selected_sido} / 클릭 시 필터링)",
        margin=dict(l=0, r=0, t=38, b=0),
        height=430,
        clickmode="event+select",
        paper_bgcolor="rgba(0,0,0,0)",
        coloraxis_colorbar=dict(title="원", thickness=14, len=0.75)
    )
    return fig

def chart_group_bar(df: pd.DataFrame) -> go.Figure:
    """시안 우측 상단: 그룹별 1인당 의료비 지출 vs 본인부담금 묶은 막대그래프"""
    group_col = "연령대" if "연령대" in df.columns else "보장구분"
    g = df.groupby(group_col, observed=False, as_index=False).agg(
        진료실인원_합=("진료실인원", "sum"),
        진료비_합=("진료비_천원", "sum"),
        급여비_합=("급여비_천원", "sum")
    )
    g["1인당 의료비"] = (g["진료비_합"] * 1000) / g["진료실인원_합"]
    g["본인부담금"] = ((g["진료비_합"] - g["급여비_합"]) * 1000) / g["진료실인원_합"]
    m = g.melt(id_vars=group_col, value_vars=["1인당 의료비", "본인부담금"], var_name="구분", value_name="금액")

    fig = px.bar(
        m, x=group_col, y="금액", color="구분", barmode="group",
        color_discrete_sequence=["#1f4e78", "#2e86de"],
        title=f"📊 {group_col}별 1인당 의료비 · 본인부담금"
    )
    fig.update_layout(margin=dict(l=10, r=10, t=38, b=10), height=205, legend=dict(orientation="h", y=1.15, x=0.5))
    return fig

def chart_scatter(df: pd.DataFrame) -> go.Figure:
    """시안 우측 중단: 인구 1만 명당 병·의원 수 vs 1인당 의료비 지출 산점도"""
    fig = px.scatter(
        df, x="인구1만명당_병의원수", y="1인당_의료비_지출",
        hover_name="시군구", color_discrete_sequence=["#2e86de"],
        title="📈 인구 1만 명당 병·의원 수 vs 1인당 의료비"
    )
    fig.update_layout(margin=dict(l=10, r=10, t=38, b=10), height=205)
    return fig

def chart_box_horizontal(df: pd.DataFrame) -> go.Figure:
    """시안 좌측 하단: 시군구별 1인당 의료비 지출 가로 상자그림"""
    fig = px.box(
        df, x="1인당_의료비_지출", orientation="h", points="outliers",
        hover_data=["시군구"], color_discrete_sequence=["#54a0ff"],
        title="📦 선택 조건 내 시군구 1인당 의료비 분포 (상자그림)"
    )
    fig.update_layout(margin=dict(l=10, r=10, t=38, b=10), height=220, xaxis_title="1인당 의료비 지출(원)")
    return fig

def chart_rank_diff(df: pd.DataFrame) -> go.Figure:
    """시안 우측 하단: 평균 대비 시군구별 의료비 편차(상위·하위 6개 지역)"""
    mean_val = df["1인당_의료비_지출"].mean()
    sub = df[["시군구", "1인당_의료비_지출"]].drop_duplicates("시군구").copy()
    sub["평균대비_차이"] = sub["1인당_의료비_지출"] - mean_val
    sub = sub.sort_values("평균대비_차이", ascending=False)
    if len(sub) > 12:
        sub = pd.concat([sub.head(6), sub.tail(6)])

    fig = px.bar(
        sub, x="시군구", y="평균대비_차이",
        color="평균대비_차이", color_continuous_scale=["#54a0ff", "#1f4e78"],
        title="📉 평균 대비 시군구 의료비 편차 (상·하위 지역)"
    )
    fig.update_layout(margin=dict(l=10, r=10, t=38, b=10), height=220, coloraxis_showscale=False, yaxis_title="평균 대비(원)")
    return fig

# ==============================================================================
# [구역 4] 데이터 로드 및 세션 상태(지도 클릭 연동) 초기화
# ==============================================================================
raw_df = load_data("merged.csv")
korea_geo = load_geojson()

if "selected_sido" not in st.session_state:
    st.session_state["selected_sido"] = "전체"

# ==============================================================================
# [구역 5] 사이드바 필터 (시안 좌측 3단 위젯 배치)
# ==============================================================================
st.sidebar.header("🎛️ 대시보드 필터")

sido_options = ["전체"] + sorted(raw_df["시도"].dropna().unique().tolist())
# 지도 클릭으로 바뀐 session_state 값을 selectbox 기본 인덱스에 동기화
current_sido_idx = sido_options.index(st.session_state["selected_sido"]) if st.session_state["selected_sido"] in sido_options else 0

sidebar_sido = st.sidebar.selectbox(
    "1️⃣ 시도 선택 (지도 클릭과 연동)",
    options=sido_options,
    index=current_sido_idx
)
if sidebar_sido != st.session_state["selected_sido"]:
    st.session_state["selected_sido"] = sidebar_sido
    st.rerun()

group_col_name = "연령대" if "연령대" in raw_df.columns else "보장구분"
group_options = ["전체"] + sorted(raw_df[group_col_name].dropna().unique().tolist())
default_g_idx = group_options.index("건강보험") if "건강보험" in group_options else 0

selected_group = st.sidebar.selectbox(
    f"2️⃣ {group_col_name} 선택",
    options=group_options,
    index=default_g_idx
)

max_p = int(min(10000, raw_df["진료실인원"].max())) if not raw_df.empty else 10000
min_patients = st.sidebar.slider(
    "3️⃣ 최소 진료실인원 (명)",
    min_value=0,
    max_value=max_p,
    value=min(1000, max_p),
    step=100
)

if st.sidebar.button("🔄 지도/지역 선택 초기화 (전국)"):
    st.session_state["selected_sido"] = "전체"
    st.rerun()

# 필터 적용
filtered_df = filter_data(raw_df, sido_val=st.session_state["selected_sido"], group_val=selected_group, min_patients=min_patients)

if filtered_df.empty:
    st.warning("⚠️ 선택한 필터 조건에 해당하는 데이터가 없습니다. 조건을 완화해 주세요.")
    st.stop()

# ==============================================================================
# [구역 6] 제목 및 상단 KPI 3개 카드 (시안 상단 3열 구조)
# ==============================================================================
st.title("같은 연령대 안에서도 시군구에 따라 1인당 의료비 지출이 얼마나 다를까?")

exp_val, oop_val, gap_val = kpi(filtered_df)
k1, k2, k3 = st.columns(3)
k1.metric(f"🩺 1인당 의료비 지출 ({st.session_state['selected_sido']})", f"{exp_val:,.0f} 원")
k2.metric("💰 1인당 본인부담금 (실제 지출)", f"{oop_val:,.0f} 원")
k3.metric("🗺️ 지역 격차 (최고 ÷ 최저)", f"{gap_val:.2f} 배", delta=f"분석 대상 {filtered_df['시군구'].nunique()}개 시군구")

# ==============================================================================
# [구역 7] 시안 레이아웃: 중앙(좌: 클릭 지도 / 우: 막대+산점도) & 하단(상자그림+편차막대)
# ==============================================================================
mid_left, mid_right = st.columns([1.15, 1.0])

with mid_left:
    # 지도에는 전국 17개 시도가 모두 보이도록 시도 필터만 제외한 데이터 전달
    map_df = filter_data(raw_df, sido_val="전체", group_val=selected_group, min_patients=min_patients)
    fig_map = make_korea_map(map_df, korea_geo, st.session_state["selected_sido"])
    # 클릭 이벤트 감지 (on_select="rerun")
    map_event = st.plotly_chart(fig_map, use_container_width=True, on_select="rerun", key="korea_map_chart")

    # 사용자가 지도의 특정 시도를 클릭했을 때 선택 지역 업데이트 후 재실행
    if map_event and "selection" in map_event and map_event["selection"]["points"]:
        clicked_sido = map_event["selection"]["points"][0].get("location")
        if clicked_sido and clicked_sido != st.session_state["selected_sido"]:
            st.session_state["selected_sido"] = clicked_sido
            st.rerun()

with mid_right:
    bar_df = filter_data(raw_df, sido_val=st.session_state["selected_sido"], group_val="전체", min_patients=min_patients)
    st.plotly_chart(chart_group_bar(bar_df), use_container_width=True)
    st.plotly_chart(chart_scatter(filtered_df), use_container_width=True)

bot_left, bot_right = st.columns([1.15, 1.0])
with bot_left:
    st.plotly_chart(chart_box_horizontal(filtered_df), use_container_width=True)
with bot_right:
    st.plotly_chart(chart_rank_diff(filtered_df), use_container_width=True)

# ==============================================================================
# [구역 8] 하단 데이터 보기 (접기/펼치기)
# ==============================================================================
with st.expander("📋 상세 데이터 보기 (펼치기/접기)"):
    st.dataframe(filtered_df, use_container_width=True)
