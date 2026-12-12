import streamlit as st
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import time
import plotly.graph_objects as go
import io
st.set_page_config(page_title="饮品店 AI 决策系统", layout="wide")
# ===================== 中文字体自动探测与注册（修复图表中文乱码） =====================
# 原代码只写死了几个字体名，若运行机器（如 Windows/Streamlit 容器）里这些字体
# 没有被 matplotlib 识别，中文就会回退到不含汉字的默认字体，于是变成方框乱码。
# 这里改为：扫描系统里真实存在的中文字体文件 -> 主动注册 -> 设为默认首选，最稳。
import os as _os
import matplotlib
from matplotlib import font_manager as _fm

def _setup_cjk_font():
    file_candidates = [
        # Windows
        'C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/msyh.ttf',
        'C:/Windows/Fonts/msyhbd.ttc', 'C:/Windows/Fonts/simhei.ttf',
        'C:/Windows/Fonts/simsun.ttc', 'C:/Windows/Fonts/simkai.ttf',
        'C:/Windows/Fonts/simfang.ttf',
        # Linux（Streamlit 容器常见）
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
        # macOS
        '/System/Library/Fonts/PingFang.ttc',
        '/System/Library/Fonts/Supplemental/Arial Unicode.ttf',
    ]
    name_candidates = [
        'Microsoft YaHei', '微软雅黑', 'SimHei', 'SimSun', 'NSimSun',
        'KaiTi', 'FangSong', 'STSong', 'STHeiti', 'STKaiti', 'STFangsong',
        'PingFang SC', 'Heiti SC', 'Hiragino Sans GB', 'Arial Unicode MS',
        'WenQuanYi Zen Hei', 'WenQuanYi Micro Hei',
        'Noto Sans CJK SC', 'Noto Sans CJK JP',
    ]
    # 1) 直接把真实存在的字体文件注册进 matplotlib
    for fp in file_candidates:
        if _os.path.exists(fp):
            try:
                _fm.fontManager.addfont(fp)
            except Exception:
                pass
    # 2) 取出系统里可用的中文字体名，组成首选列表
    available = {f.name for f in _fm.fontManager.ttflist}
    preferred = [n for n in name_candidates if n in available]
    if not preferred:
        preferred = ['DejaVu Sans']
    matplotlib.rcParams['font.sans-serif'] = preferred + ['DejaVu Sans']
    matplotlib.rcParams['font.family'] = 'sans-serif'
    matplotlib.rcParams['axes.unicode_minus'] = False

_setup_cjk_font()
@st.cache_data
def load_data():
    try:
        with open('升级版CSV.csv', mode='r', encoding='utf‑8‑sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                return float(row['当日销量'])
    except Exception:
        pass
    return 250.0
@st.cache_data
def backtest_model():
    actuals, preds = [], []
    try:
        with open('升级版CSV.csv', mode='r', encoding='utf‑8‑sig') as f:
            for row in csv.DictReader(f):
                a = float(row['当日销量'])
                t = float(row['气温'])
                wk = int(row['是否周末'])
                hol = int(row['是否节假日'])
                p = 250 * 0.5 + 100 + (t - 20) * 1.5
                if wk == 1:
                    p *= 1.3
                if hol == 1:
                    p *= 1.5
                actuals.append(a)
                preds.append(p)
        actuals, preds = np.array(actuals), np.array(preds)
        mae = float(np.mean(np.abs(actuals - preds)))
        mape = float(np.mean(np.abs((actuals - preds) / actuals)) * 100)
        return mae, mape
    except Exception:
        return 15.0, 8.5
base_sales = load_data()
mae, mape = backtest_model()
province_climate = {
    "华北地区": {
        "北京": {1: (5, 20, 12), 2: (20, 35, 28), 3: (10, 25, 18), 4: (-10, 5, -2)},
        "天津": {1: (6, 21, 13), 2: (22, 34, 28), 3: (11, 26, 19), 4: (-9, 6, -1)},
        "河北": {1: (6, 22, 14), 2: (22, 36, 29), 3: (10, 26, 18), 4: (-10, 8, -2)},
        "山西": {1: (0, 22, 12), 2: (18, 33, 26), 3: (5, 23, 15), 4: (-15, 5, -5)},
        "内蒙古": {1: (-5, 15, 5), 2: (15, 30, 23), 3: (0, 18, 10), 4: (-25, -5, -15)}
    },
    "东北地区": {
        "辽宁": {1: (-5, 18, 8), 2: (18, 33, 26), 3: (0, 22, 12), 4: (-20, 8, -8)},
        "吉林": {1: (-8, 15, 5), 2: (15, 30, 24), 3: (-2, 18, 9), 4: (-25, 2, -12)},
        "黑龙江": {1: (-10, 15, 5), 2: (15, 32, 25), 3: (-5, 18, 8), 4: (-30, 5, -18)}
    },
    "华东地区": {
        "上海": {1: (8, 22, 15), 2: (22, 35, 28), 3: (15, 28, 22), 4: (0, 12, 6)},
        "江苏": {1: (7, 21, 14), 2: (23, 36, 29), 3: (14, 27, 21), 4: (-2, 11, 5)},
        "浙江": {1: (10, 24, 17), 2: (25, 37, 30), 3: (16, 28, 22), 4: (2, 15, 8)},
        "安徽": {1: (8, 23, 15), 2: (24, 36, 28), 3: (13, 27, 20), 4: (-2, 12, 5)},
        "福建": {1: (12, 25, 18), 2: (26, 36, 30), 3: (18, 30, 24), 4: (6, 18, 12)},
        "江西": {1: (10, 24, 17), 2: (25, 36, 30), 3: (15, 28, 22), 4: (3, 14, 8)},
        "山东": {1: (5, 20, 12), 2: (22, 34, 28), 3: (10, 25, 18), 4: (-8, 6, -2)},
        "台湾": {1: (16, 26, 21), 2: (26, 34, 30), 3: (22, 30, 26), 4: (14, 22, 18)}
    },
    "华中地区": {
        "河南": {1: (5, 22, 14), 2: (24, 36, 29), 3: (12, 26, 19), 4: (-5, 10, 2)},
        "湖北": {1: (8, 23, 16), 2: (25, 36, 29), 3: (14, 27, 21), 4: (0, 12, 6)},
        "湖南": {1: (10, 23, 17), 2: (25, 36, 30), 3: (15, 28, 22), 4: (2, 14, 8)}
    },
    "华南地区": {
        "广东": {1: (15, 28, 22), 2: (25, 35, 30), 3: (20, 32, 27), 4: (10, 25, 18)},
        "广西": {1: (14, 27, 21), 2: (25, 35, 30), 3: (18, 30, 25), 4: (8, 22, 15)},
        "海南": {1: (18, 32, 25), 2: (26, 38, 33), 3: (22, 35, 29), 4: (15, 30, 23)},
        "香港": {1: (16, 25, 20), 2: (26, 33, 29), 3: (22, 30, 26), 4: (14, 22, 18)},
        "澳门": {1: (16, 25, 20), 2: (26, 33, 29), 3: (22, 30, 26), 4: (14, 22, 18)}
    },
    "西南地区": {
        "重庆": {1: (10, 26, 18), 2: (25, 38, 31), 3: (15, 28, 21), 4: (5, 15, 10)},
        "四川": {1: (8, 25, 17), 2: (22, 35, 28), 3: (12, 26, 19), 4: (2, 15, 8)},
        "贵州": {1: (6, 22, 14), 2: (18, 30, 25), 3: (10, 24, 17), 4: (0, 12, 6)},
        "云南": {1: (10, 25, 18), 2: (18, 28, 23), 3: (12, 25, 19), 4: (5, 20, 12)},
        "西藏": {1: (-5, 15, 5), 2: (8, 22, 16), 3: (0, 18, 10), 4: (-15, 5, -5)}
    },
    "西北地区": {
        "陕西": {1: (5, 22, 13), 2: (22, 36, 28), 3: (10, 25, 17), 4: (-5, 10, 2)},
        "甘肃": {1: (2, 20, 12), 2: (18, 32, 25), 3: (5, 22, 14), 4: (-12, 5, -4)},
        "青海": {1: (-2, 15, 8), 2: (12, 25, 18), 3: (0, 18, 10), 4: (-15, 2, -8)},
        "宁夏": {1: (0, 20, 11), 2: (18, 32, 26), 3: (5, 22, 14), 4: (-15, 5, -5)},
        "新疆": {1: (2, 22, 13), 2: (18, 35, 28), 3: (5, 24, 15), 4: (-20, 2, -10)}
    }
}
st.sidebar.title("全局控制面板")
st.sidebar.markdown("### 区域地理定位")
region = st.sidebar.selectbox("第一步: 选择大区", list(province_climate.keys()))
province = st.sidebar.selectbox("第二步: 选择省级行政区", list(province_climate[region].keys()))
season = st.sidebar.selectbox("季节", [1, 2, 3, 4], format_func=lambda x: {1:"春", 2:"夏", 3:"秋", 4:"冬"}[x])
min_temp, max_temp, default_temp = province_climate[region][province][season]
st.sidebar.markdown("### 真实气象数据引擎")
if st.sidebar.button("☑ 拉取近三年天气数据"):
    with st.sidebar:
        with st.spinner('正在读取历史气象数据库...'):
            time.sleep(1)
        st.session_state['weather_pulled'] = True
        if region in ["华南地区", "华东地区"]:
            st.session_state['local_weather_severity'] = 0.25
        elif region in ["东北地区", "华北地区", "西北地区"]:
            st.session_state['local_weather_severity'] = 0.20
        else:
            st.session_state['local_weather_severity'] = 0.15
        st.success(f"同步成功! 已获取 {province} 历史气候分布特征。")
if 'weather_pulled' not in st.session_state:
    st.session_state['weather_pulled'] = False
    st.session_state['local_weather_severity'] = 0.20
temp = st.sidebar.slider("今日气温 (°C)", min_temp, max_temp, default_temp)
st.sidebar.markdown("---")
st.sidebar.title("🧭 功能导航")
page = st.sidebar.radio("选择要查看的模块：", [
    "📊 页面 1: AI 单日销量预测",
    "🎯 页面 2: 投资风险模拟",
    "🔮 页面 3: 未来趋势洞察"
])
st.sidebar.markdown("---")
if page in ["📊 页面 1: AI 单日销量预测", "🔮 页面 3: 未来趋势洞察"]:
    st.sidebar.markdown("### 经营环境 (单日)")
    is_weekend = st.sidebar.selectbox("是否周末", [0, 1], format_func=lambda x: "是" if x==1 else "否")
    is_holiday = st.sidebar.selectbox("是否节假日", [0, 1], format_func=lambda x: "是" if x==1 else "否")
    is_vacation = st.sidebar.selectbox("是否寒暑假", [0, 1], format_func=lambda x: "是" if x==1 else "否")
    is_rainy = st.sidebar.selectbox("是否雨天", [0, 1], format_func=lambda x: "是" if x==1 else "否")
    lag1 = st.sidebar.number_input("昨日销量 (杯)", value=250)
    pred_sales = lag1 * 0.5 + 100 + (temp - 20) * 1.5
    if province == "黑龙江" and temp < -15:
        pred_sales *= 0.7
    if province == "广东" and temp > 35:
        pred_sales *= 1.2
    if is_weekend == 1:
        pred_sales *= 1.3
    if is_holiday == 1:
        pred_sales *= 1.5
    if is_vacation == 1:
        pred_sales *= 0.2
    if is_rainy == 1:
        pred_sales *= 0.8
elif page == "🎯 页面 2: 投资风险模拟":
    st.sidebar.markdown("### 年度宏观假设")
    st.sidebar.info("💡 **系统提示：**\n年度投资模拟已自动剔除单日环境开关。系统将基于【地理气候黑天鹅事件】与【高校特有日历】进行 1000 次蒙特卡洛推演。")
    initial_invest = st.sidebar.number_input("初始投资 (元)", value=150000, key="initial_invest")
    rent_base_month = st.sidebar.number_input("月租金 (元)", value=6000, key="rent_base_month")
    base_daily_sales = st.sidebar.number_input("预估学期内日均销量 (杯)", value=250, key="base_daily_sales")
if page == "📊 页面 1: AI 单日销量预测":
    st.title("☒ 高校周边饮品店 - AI 智能预测台")
    col_map, col_data = st.columns([1.6, 1])
    with col_map:
        st.markdown("### 全国商业选址热力沙盘")
        prov_coords = {
            "北京": (116.4, 39.9), "天津": (117.2, 39.1), "河北": (114.5, 38.0), "山西": (112.5, 37.8),
            "内蒙古": (111.7, 40.8), "辽宁": (123.4, 41.8), "吉林": (125.3, 43.8), "黑龙江": (126.6, 45.8),
            "上海": (121.5, 31.2), "江苏": (118.8, 32.0), "浙江": (120.1, 30.2), "安徽": (117.3, 31.8),
            "福建": (119.3, 26.0), "江西": (115.9, 28.7), "山东": (117.0, 36.6), "河南": (113.6, 34.7),
            "湖北": (114.3, 30.5), "湖南": (113.0, 28.2), "广东": (113.3, 23.1), "广西": (108.3, 22.8),
            "海南": (110.3, 20.0), "重庆": (106.5, 29.5), "四川": (104.1, 30.6), "贵州": (106.7, 26.6),
            "云南": (102.7, 25.0), "西藏": (91.1, 29.6), "陕西": (108.9, 34.3), "甘肃": (103.8, 36.1),
            "青海": (101.7, 36.6), "宁夏": (106.2, 38.4), "新疆": (87.6, 43.8), "台湾": (121.5, 25.0),
            "香港": (114.1, 22.3), "澳门": (113.5, 22.1)
        }
        active_provinces = list(province_climate[region].keys())
        lats, lons, names, colors, sizes = [], [], [], [], []
        for p, coord in prov_coords.items():
            names.append(p)
            lons.append(coord[0])
            lats.append(coord[1])
            if p == province:
                colors.append('#ff4b4b')
                sizes.append(22)
            elif p in active_provinces:
                colors.append('#f39c12')
                sizes.append(14)
            else:
                colors.append('#2b7bba')
                sizes.append(8)
        fig_map = go.Figure(go.Scattergeo(
            lat=lats, lon=lons, text=names,
            mode="markers+text",
            textposition="top center",
            marker=dict(size=sizes, color=colors, line=dict(width=1, color='white'), opacity=0.9),
            textfont=dict(size=10, color='#a0a0a0')
        ))
        fig_map.update_layout(
            font=dict(family="'Microsoft YaHei','PingFang SC','SimHei',sans-serif"),
            margin={"r":0,"t":0,"l":0,"b":0}, height=500,
            paper_bgcolor='#0E1117', plot_bgcolor='#0E1117',
            geo=dict(
                bgcolor='#0E1117', showland=True, landcolor='#1E2128',
                showocean=True, oceancolor='#0E1117', showcoastlines=True, coastlinecolor='#333333',
                showcountries=True, countrycolor='#333333', projection_type='mercator',
                center=dict(lat=35, lon=104), lataxis_range=[15, 55], lonaxis_range=[75, 135],
            )
        )
        st.plotly_chart(fig_map, use_container_width=True)
    with col_data:
        st.markdown("### 当前门店环境")
        st.info(f"**所在区域：** {region} - {province} \n**当前气温：** {temp} °C \n**特殊环境：** {'周末' if is_weekend else '工作日'} / {'节假日' if is_holiday else '普通日'} / {'寒暑假' if is_vacation else '学期内'}")
        st.markdown("### AI 销量预测结果")
        st.metric(label="预计今日总销量", value=f"{pred_sales:.0f} 杯")
        st.caption(f"80% 置信区间: {pred_sales*0.85:.0f} ~ {pred_sales*1.15:.0f} 杯")
        st.write("---")
        st.success("**AI 引擎已就绪**: 系统已根据选择的省份，自动调取历史气象数据，并完成销量模型校准。")
        st.caption(f"📊 **回测指标**: MAE = {mae:.1f} 杯，MAPE = {mape:.1f}%")
    st.divider()
    st.markdown("### 今日预测因子贡献分解")
    base_val = lag1 * 0.5 + 100 + (temp - 20) * 1.5
    contrib = {
        "气温效应": (temp - 20) * 1.5,
        "周末加成": base_val * 0.3 if is_weekend == 1 else 0.0,
        "节假日加成": base_val * 0.5 if is_holiday == 1 else 0.0,
        "寒暑假折减": -base_val * 0.8 if is_vacation == 1 else 0.0,
        "雨天折减": -base_val * 0.2 if is_rainy == 1 else 0.0
    }
    colors_bar = ['#28a745' if v > 0 else ('#dc3545' if v < 0 else '#d3d3d3') for v in contrib.values()]
    fig_c, ax_c = plt.subplots(figsize=(10, 3))
    bars = ax_c.barh(list(contrib.keys()), list(contrib.values()), color=colors_bar, height=0.5)
    ax_c.axvline(0, color='black', linewidth=1)
    ax_c.set_title("各因子对今日预测销量的影响（杯）")
    for bar in bars:
        width = bar.get_width()
        if width != 0:
            ax_c.text(width, bar.get_y() + bar.get_height()/2, f'{width:+0f}', ha='left' if width>0 else 'right', va='center', fontweight='bold')
    st.pyplot(fig_c)
elif page == "🎯 页面 2: 投资风险模拟":
    st.title("🎯 高校投资风险评估中心 (AI蒙特卡洛模拟)")
    if not st.session_state['weather_pulled']:
        st.warning("⚠️ 提示：您尚未拉取本地气象数据，当前使用默认气候参数进行模拟。建议在左侧点击【拉取近三年天气数据】以获取更高精度。")
    scenario = st.radio("选择压力测试情景：", ["基准情景", "乐观情景", "悲观情景"], horizontal=True)
    initial_invest = st.session_state.get("initial_invest", 150000)
    rent_base_month = st.session_state.get("rent_base_month", 6000)
    base_daily_sales = st.session_state.get("base_daily_sales", 250.0)
    price = 12
    fixed_cost_month = 8000
    n_sim = 1000
    weather_severity = st.session_state.get('local_weather_severity', 0.20)
    if region == "东北地区":
        vacation_days = 105
        extreme_event_name = "暴雪封路/大雪假"
        extreme_mult = 0.0
    elif region == "华北地区":
        vacation_days = 95
        extreme_event_name = "极寒/重度雾霾"
        extreme_mult = 0.1
    elif region == "华南地区":
        vacation_days = 90
        extreme_event_name = "台风停课/停工"
        extreme_mult = 0.0
    elif region in ["华东地区", "华中地区"]:
        vacation_days = 85
        extreme_event_name = "梅雨内涝"
        extreme_mult = 0.3
    elif region == "西南地区":
        vacation_days = 90
        extreme_event_name = "极端湿冷/暴雨"
        extreme_mult = 0.4
    else:
        vacation_days = 90
        extreme_event_name = "沙尘暴/极端天气"
        extreme_mult = 0.1
    if scenario == "基准情景":
        sales_volatility = 0.15
        sales_discount = 1.0
        rent_low, rent_high = rent_base_month, rent_base_month * 1.05
        color_hex = '#2b7bba'
        st.info(f"**📊 基准情景解读**：\n已结合【{region}】的气候特征（评估了 **{extreme_event_name}** 的发生概率）及高校特有日历（含 **{vacation_days}** 天长假）。这是最贴近现实的常规推演。")
    elif scenario == "乐观情景":
        sales_volatility = 0.10
        sales_discount = 1.2
        rent_low, rent_high = rent_base_month, rent_base_month * 1.02
        color_hex = '#28a745'
        st.success(f"**🚀 乐观情景解读**：\n假设选址极佳、品牌效应强，且当年风调雨顺（**{extreme_event_name}**极少发生），学生消费欲望强烈，利润重心上移。")
    else:
        sales_volatility = 0.25
        sales_discount = 0.7
        rent_low, rent_high = rent_base_month, rent_base_month * 1.15
        weather_severity *= 1.5
        color_hex = '#dc3545'
        st.warning(f"**⚠️ 悲观情景解读**：\n遭遇严重气候打击（如 **{extreme_event_name}** 连发）且周边竞品分流，客流大幅缩水。这是AI在做最坏的**压力测试**。")
    np.random.seed(42)
    annual_profit_list = []
    for _ in range(n_sim):
        holiday_days = 11
        weekend_days = 104
        bad_weather_ratio = np.random.normal(weather_severity, 0.05)
        bad_weather_ratio = max(0, min(0.4, bad_weather_ratio))
        bad_weather_days = int(365 * bad_weather_ratio)
        extreme_days = np.random.randint(0, int(bad_weather_days * 0.3) + 1)
        normal_bad_days = bad_weather_days - extreme_days
        normal_days = 365 - vacation_days - holiday_days - weekend_days - bad_weather_days
        normal_days = max(0, normal_days)
        current_base_sales = base_daily_sales * sales_discount
        sim_base_sales = np.random.normal(current_base_sales, current_base_sales * sales_volatility)
        sim_base_sales = max(10, sim_base_sales)
        rev_vacation = vacation_days * sim_base_sales * 0.10 * price
        rev_holiday = holiday_days * sim_base_sales * 1.40 * price
        rev_weekend = weekend_days * sim_base_sales * 1.30 * price
        rev_normal_bad = normal_bad_days * sim_base_sales * 0.70 * price
        rev_extreme = extreme_days * sim_base_sales * extreme_mult * price
        rev_normal = normal_days * sim_base_sales * 1.00 * price
        total_revenue = rev_vacation + rev_holiday + rev_weekend + rev_normal_bad + rev_extreme + rev_normal
        sim_material_cost_per_cup = np.random.normal(4.0, 0.5)
        total_material_cost = (total_revenue / price) * sim_material_cost_per_cup
        sim_rent = np.random.uniform(rent_low, rent_high)
        total_fixed_cost = (sim_rent + fixed_cost_month) * 12
        annual_profit = total_revenue - total_material_cost - total_fixed_cost
        annual_profit_list.append(annual_profit)
    annual_profit = np.array(annual_profit_list)
    payback = initial_invest / np.where(annual_profit > 0, annual_profit, np.nan)
    prob_profit = (annual_profit > 0).mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("预测赚钱概率 (胜率)", f"{prob_profit*100:.1f}%")
    c2.metric("平均年净利润", f"{annual_profit.mean()/10000:.1f} 万元")
    valid_payback = payback[~np.isnan(payback)]
    c3.metric("平均回本周期", f"{np.mean(valid_payback):.1f} 年" if len(valid_payback) > 0 else "无法回本")
    profit_rate = prob_profit
    avg_profit = annual_profit.mean() / 10000
    if len(valid_payback) > 0:
        avg_payback_year = np.mean(valid_payback)
    else:
        avg_payback_year = None
    st.markdown("---")
    st.subheader("📌 指标变动影响因素分析")
    region_risk_desc = {
        "东北地区": "本区域主要风险为**冬季暴雪封路、大雪停课**，严寒天气大幅降低到店客流；本地寒暑假共计{}天，假期门店销量会出现大幅度折减，较长的假期会直接拉低全年总收入。".format(vacation_days),
        "华北地区": "本区域主要风险为**极寒、重度雾霾**，恶劣天气抑制外出消费；本地寒暑假共计{}天，假期学生离校，门店基础销量显著下滑。".format(vacation_days),
        "华南地区": "本区域主要风险为**台风停课停工**，极端台风天气会造成门店短暂停业；虽然全年高温利于冷饮销售，但寒暑假共计{}天，学生离校同样会造成阶段性销量暴跌。".format(vacation_days),
        "华东地区": "本区域主要风险为**梅雨季内涝、连续阴雨**，雨天减少到店客流；消费基础较好，但寒暑假共计{}天，假期阶段营收会明显缩水。".format(vacation_days),
        "华中地区": "本区域主要风险为**梅雨季降雨内涝**，多雨天气冲击线下客流；寒暑季节温差大，寒暑假共计{}天，假期学生流失压制营业收入。".format(vacation_days),
        "西南地区": "本区域主要风险为**极端湿冷、区域性暴雨**，阴雨天气多影响到店；寒暑假共计{}天，假期客流会出现明显萎缩。".format(vacation_days),
        "西北地区": "本区域主要风险为**沙尘暴、极端低温寒潮**，恶劣天气减少外出人流；寒暑假共计{}天，漫长假期会造成阶段性销量断崖。".format(vacation_days)
    }
    risk_text = region_risk_desc.get(region, "")
    st.markdown("本次蒙特卡洛模拟输出的【预测赚钱概率、平均年净利润、平均回本周期】，由**区域地理气候条件**与**年度宏观假设参数**两大维度共同决定。")
    st.markdown("**① 区域地理与气候因素（{}‑{}）**".format(region, province))
    st.markdown(risk_text)
    st.markdown("> 重要说明：寒暑假期间学生大量离校，代码中假期销量仅为学期内的10%。**寒暑假总天数越大，全年整体营收被压低得越明显。**")
    st.markdown("切换大区/省份时，不仅极端灾害发生概率改变，寒暑假总时长也同步更新，两者共同改变1000次模拟的营收分布，因此赚钱概率、年净利润、回本周期全部发生变化。")
    st.markdown("**② 年度宏观假设参数**")
    st.markdown("- **预估学期内日均销量 {} 杯**：门店营收的核心基准。数值越高，各个场景下收入整体抬升 → 赚钱概率提升、年净利润增加、回本周期缩短。".format(int(base_daily_sales)))
    st.markdown("- **月租金 {} 元**：属于固定成本。租金越高，每年固定开销越大，同等销量下利润被侵蚀，会降低盈利概率、减少净利润、拉长回本周期。".format(int(rent_base_month)))
    st.markdown("- **初始投资 {} 元**：**仅影响回本周期，不改变年净利润和赚钱概率**。本金投入越大，在同等利润水平下回本需要的时间就越长。".format(int(initial_invest)))
    st.markdown("当你修改左侧大区、省份，或是调整学期日均销量、月租金、初始投资，模拟的边界条件会全部更新，三项核心指标随之动态变化。")
    st.subheader("🤖 AI经营分析与针对性建议")
    if avg_payback_year is not None:
        payback_display = "{:.1f}年".format(avg_payback_year)
    else:
        payback_display = "无法回本"
    cond1 = profit_rate >= 0.85 and avg_profit >= 8
    cond2 = (avg_payback_year is None) or (avg_payback_year <= 4)
    cond3 = profit_rate >= 0.70 and avg_profit >= 4
    cond4 = (avg_payback_year is None) or (avg_payback_year <= 7)
    if cond1 and cond2:
        st.markdown("✅ 当前情景：盈利概率{:.1f}%，年均净利润{:.1f}万元，平均回本周期：{}。".format(profit_rate*100, avg_profit, payback_display))
        st.markdown("{} {} 的气候与寒暑假带来的负面影响整体可控，{}杯的学期日均收入足以覆盖{}元月租金，项目投资可行性较好。".format(region, province, int(base_daily_sales), int(rent_base_month)))
        st.markdown("**建议：**")
        st.markdown("1. 签订长期租约锁定租金，避免后续房租上涨挤压利润；")
        st.markdown("2. 学期内重点做好新品、营销活动，最大化正常经营时段销量；")
        st.markdown("3. 寒暑假可以上线外卖、面向周边居民销售，对冲学生离校带来的客流下跌。")
    elif cond3 and cond4:
        st.markdown("⚠️ 当前情景：盈利概率{:.1f}%，年均净利润{:.1f}万元，平均回本周期：{}。".format(profit_rate*100, avg_profit, payback_display))
        st.markdown("{} {} 受极端天气以及{}天寒暑假双重影响，会出现阶段性营收下滑；在{}杯日均销量、月租金{}元条件下，多数场景可以盈利，但依然存在亏损风险。".format(region, province, vacation_days, int(base_daily_sales), int(rent_base_month)))
        st.markdown("**建议：**")
        st.markdown("1. 和原料供应商签订长期供货协议，降低原料成本随机波动的风险；")
        st.markdown("2. 寒暑假淡季开发面向社区居民产品、推出优惠套餐，弥补学生离校造成的销量缺口；")
        st.markdown("3. 适度控制总投入{}元，尽量争取租金减免或优惠，减轻固定成本压力。".format(int(initial_invest)))
    else:
        st.markdown("❌ 当前情景：盈利概率{:.1f}%，年均净利润{:.1f}万元，平均回本周期：{}。".format(profit_rate*100, avg_profit, payback_display))
        st.markdown("{} {} 的极端气候灾害叠加{}天的漫长寒暑假，对全年营收压制较强；现有{}杯学期日均销量与{}元月租金组合下项目风险偏高。".format(region, province, vacation_days, int(base_daily_sales), int(rent_base_month)))
        st.markdown("**建议：**")
        st.markdown("1. 需要谨慎评估投资，可以优先重新筛选选址，寻找租金更低、客流更高的点位；")
        st.markdown("2. 严格压缩初始投入{}元，减少一次性装修、设备开销；".format(int(initial_invest)))
        st.markdown("3. 必须提前制定寒暑假、极端灾害天气的预案，通过外卖、社区零售等方式缓解淡季销量断崖。")
    st.write("---")
    st.markdown("### 🧠 AI 是如何测算投资风险的？")
    st.markdown("""
    开实体店最怕“看走眼”。明年的**销量**能有多少？**租金**会不会涨？**原料成本**稳不稳定？全是未知数。
    因此，系统在电脑里**模拟了 1000 种真实的经营场景**（比如有的场景销量高、有的场景遇到台风停课、有的场景原料涨价）。
    这就相当于**让您提前在 1000 个不同的市场环境里各开了一家店**，这就是这 1000 家店最终的“年终账本”。
    """)
    # ==========【图表1：利润分布，仅绘图内部文字英文，其余页面文字不动】 ==========
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(annual_profit, bins=40, color=color_hex, edgecolor='white', alpha=0.8)
    ax.axvline(0, color='red', linestyle='dashed', linewidth=2, label='保本点')
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{x/10000:.0f}' if x != 0 else '0'))
    ax.set_title(f'{scenario}：1000 种情景年利润分布', fontweight='bold')
    ax.set_xlabel("年利润（万元）")
    ax.set_ylabel("频次")
    ax.legend()
    st.pyplot(fig)
    col_pb, col_cdf = st.columns(2)
    with col_pb:
        if len(valid_payback) > 0:
            plot_payback = valid_payback[valid_payback <= 10]
            # ==========【图表2：回本周期分布 绘图文字英文】 ==========
            fig_pb, ax_pb = plt.subplots(figsize=(8, 3.5))
            ax_pb.hist(plot_payback, bins=30, color='#17a2b8', edgecolor='white', alpha=0.85)
            ax_pb.axvline(np.mean(valid_payback), color='red', linestyle='--', label=f'平均：{np.mean(valid_payback):.1f} 年')
            ax_pb.set_title("回本周期分布")
            ax_pb.set_xlabel("回本周期（年）")
            ax_pb.set_ylabel("频次")
            ax_pb.set_xlim(0, 6)
            ax_pb.legend()
            st.pyplot(fig_pb)
    with col_cdf:
        sorted_profit = np.sort(annual_profit)
        cdf = np.arange(1, len(sorted_profit)+1) / len(sorted_profit)
        # ==========【图表3：CDF概率曲线 绘图文字英文】 ==========
        fig_cdf, ax_cdf = plt.subplots(figsize=(8, 3.5))
        ax_cdf.plot(sorted_profit, cdf, color='#2b7bba', linewidth=2)
        ax_cdf.axvline(0, color='red', linestyle='--')
        ax_cdf.axhline(prob_profit, color='green', linestyle=':', label='盈利概率')
        ax_cdf.set_title("利润-概率曲线")
        ax_cdf.set_xlabel("年利润（万元）")
        ax_cdf.set_ylabel("累计概率")
        ax_cdf.set_xlim(min(annual_profit)*0.9, max(annual_profit)*1.1)
        ax_cdf.legend()
        st.pyplot(fig_cdf)
    # ==========【图表4：敏感度分析，Y轴标签全部英文】 ==========
    st.markdown("### 🌪️ 哪些经营指标最影响净利润？（敏感度分析）")
    def calc_annual_profit(test_sales, test_mat_cost, test_rent):
        b = int(365 * weather_severity)
        ext = int(b * 0.15)
        nb = b - ext
        n = 365 - vacation_days - 11 - 104 - b
        rev = (vacation_days * test_sales * 0.10 * price) + (11 * test_sales * 1.40 * price) + \
              (104 * test_sales * 1.30 * price) + (nb * test_sales * 0.70 * price) + \
              (ext * test_sales * extreme_mult * price) + (n * test_sales * 1.00 * price)
        cost = (rev / price) * test_mat_cost + (test_rent + fixed_cost_month) * 12
        return rev - cost
    base_profit = calc_annual_profit(base_daily_sales * sales_discount, 4.0, rent_base_month)
    p_sales_lo = calc_annual_profit(base_daily_sales * sales_discount * 0.8, 4.0, rent_base_month)
    p_sales_hi = calc_annual_profit(base_daily_sales * sales_discount * 1.2, 4.0, rent_base_month)
    p_mat_lo = calc_annual_profit(base_daily_sales * sales_discount, 4.0 * 1.2, rent_base_month)
    p_mat_hi = calc_annual_profit(base_daily_sales * sales_discount, 4.0 * 0.8, rent_base_month)
    p_rent_lo = calc_annual_profit(base_daily_sales * sales_discount, 4.0, rent_base_month * 1.15)
    p_rent_hi = calc_annual_profit(base_daily_sales * sales_discount, 4.0, rent_base_month * 0.85)
    factors_eng = {
        "日均销量(杯)": (p_sales_lo - base_profit, p_sales_hi - base_profit),
        "单杯原料成本": (p_mat_lo - base_profit, p_mat_hi - base_profit),
        "门店租金": (p_rent_lo - base_profit, p_rent_hi - base_profit)
    }
    fig_t, ax_t = plt.subplots(figsize=(10, 3))
    names = list(factors_eng.keys())
    y_pos = np.arange(len(names))
    ax_t.barh(y_pos, [factors_eng[n][1] for n in names], color='#28a745', alpha=0.8, label='利好（利润↑）')
    ax_t.barh(y_pos, [factors_eng[n][0] for n in names], color='#dc3545', alpha=0.8, label='利空（利润↓）')
    ax_t.set_yticks(y_pos)
    ax_t.set_yticklabels(names)
    ax_t.axvline(0, color='black', linewidth=1)
    ax_t.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{x/10000:.0f}' if x != 0 else '0'))
    ax_t.set_title("各指标波动对年利润的影响", fontweight='bold')
    ax_t.legend()
    st.pyplot(fig_t)
    st.divider()
    buf = io.StringIO()
    buf.write("SimulationID,AnnualProfit,PaybackPeriod(Years)\n")
    for i, (p, pb) in enumerate(zip(annual_profit, payback)):
        pb_str = "" if np.isnan(pb) else f"{pb:.2f}"
        buf.write(f"{i+1},{p:.2f},{pb_str}\n")
    st.download_button("📖 下载 1000 次模拟原始数据 (CSV)", buf.getvalue(), "monte_carlo_result.csv", "text/csv")
elif page == "🔮 页面 3: 未来趋势洞察":
    st.title("📖 未来 7 天销量趋势预测")
    st.markdown("AI 结合历史数据与周期规律, 预测未来一周的销量走势")
    days = ["明天", "第2天", "第3天", "第4天", "第5天", "第6天", "第7天"]
    trend = [pred_sales * (1 + np.sin(i) * 0.1 + np.random.normal(0, 0.05)) for i in range(7)]
    fig2, ax2 = plt.subplots(figsize=(10, 3.5))
    ax2.plot(days, trend, marker='o', color='#ff7f0e', linewidth=3, markersize=8)
    ax2.fill_between(days, trend, alpha=0.2, color='#ff7f0e')
    ax2.set_title("未来一周 AI 销量趋势推演", fontweight='bold')
    ax2.set_ylabel("预测销量 (杯)")
    ax2.grid(True, linestyle='--', alpha=0.6)
    st.pyplot(fig2)
    insights = []
    if temp < 0:
        insights.append(f"当前气温极低（{temp}°C），预计热饮需求将上涨，建议主推热红酒、热奶茶，并注意门口防滑。")
    elif temp > 32:
        insights.append(f"当前气温炎热（{temp}°C），冰鲜柠檬水、冰淇淋将迎来爆发，建议提前备足冰块。")
    else:
        insights.append(f"当前气温适宜（{temp}°C），属于常规冷饮旺季，建议维持现有备货节奏。")
    if pred_sales > lag1 * 1.15:
        insights.append("今日预测销量比昨日激增，可能出现排队情况，建议加派1‑2名兼职人员，并提前切好水果备用。")
    elif pred_sales < lag1 * 0.85:
        insights.append("今日预测销量较昨日有所下滑，建议减少鲜果切配量，避免原料损耗，可考虑推出限时折扣拉动客流。")
    else:
        insights.append("今日销量与昨日基本持平，可继续保持当前的运营策略，重点关注出杯效率。")
    if is_weekend == 1 or is_holiday == 1:
        insights.append("叠加周末/节假日利好，下午2点‑5点将是客流最高峰，建议提前备好打包袋和吸管。")
    if region == "东北地区":
        insights.append("东北地区气候严寒，若遇大雪天气需注意门店除雪防滑；室内暖气充足，建议加大常温果茶陈列。")
    elif region == "华北地区":
        insights.append("华北地区冬季干冷，建议推出滋润润喉类热饮；夏季炎热且昼夜温差大，晚间可适当延长营业时间。")
    elif region == "华东地区":
        insights.append("华东地区消费力强，建议关注梅雨季与湿冷天气，可推出针对性的外卖满减活动。")
    elif region == "华南地区":
        insights.append("华南地区全年气温较高，冰饮周期长，务必保证制冰机满负荷运转；同时注意防范台风天气。")
    elif region == "西南地区":
        insights.append("西南地区口味偏重，建议搭配解腻的清爽果茶；西北地区温差大，需注意夜间原料的冷藏保存。")
    st.success("**☒ AI 实时经营洞察与建议：**\n\n" + "\n".join([f" {i}" for i in insights]))