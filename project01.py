from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

# 生活美學柔和配色（暖杏、鼠尾草綠、陶土粉、霧藍、奶油沙）
AESTHETIC_PALETTE = ["#7A9E9F", "#D98A6C", "#8FA98B", "#C9A86A", "#9B89B3", "#6D8BA3"]
ACCENT_PRIMARY = "#6D8BA3"
ACCENT_SECONDARY = "#D98A6C"

DATA_DIR = Path(__file__).parent / "data" / "raw"

CATEGORY_LABELS = {
    "beauty": "beauty（美妝保養）",
    "electronics": "electronics（3C家電）",
    "fashion": "fashion（服飾配件）",
    "grocery": "grocery（生鮮食品）",
    "home": "home（居家生活）",
    "sports": "sports（運動戶外）",
}
LABEL_TO_CATEGORY = {v: k for k, v in CATEGORY_LABELS.items()}

SEGMENT_LABELS = {
    "new": "new（新客）",
    "growth": "growth（成長客）",
    "vip": "vip（VIP 客群）",
}
LABEL_TO_SEGMENT = {v: k for k, v in SEGMENT_LABELS.items()}


@st.cache_data
def load_data() -> pd.DataFrame:
    # 1. 只讀取必要欄位，並使用 pyarrow 加速讀取
    orders = pd.read_csv(
        DATA_DIR / "orders.csv",
        usecols=["order_id", "customer_id", "order_date", "status"],
        parse_dates=["order_date"],
        engine="pyarrow",
    )

    # 2. 提早過濾已完成訂單，大幅減少後續 merge 規模
    orders = orders.loc[
        orders["status"] == "completed", ["order_id", "customer_id", "order_date"]
    ]

    order_items = pd.read_csv(
        DATA_DIR / "order_items.csv",
        usecols=["order_id", "product_id", "quantity", "unit_price", "discount_rate"],
        engine="pyarrow",
    )

    products = pd.read_csv(
        DATA_DIR / "products.csv",
        usecols=["product_id", "category"],
        dtype={"category": "category"},
        engine="pyarrow",
    )

    customers = pd.read_csv(
        DATA_DIR / "customers.csv",
        usecols=["customer_id", "segment"],
        dtype={"segment": "category"},
        engine="pyarrow",
    )

    # 3. 先用 inner join 過濾掉非 completed 訂單的明細
    sales = (
        order_items.merge(orders, on="order_id", how="inner", validate="many_to_one")
        .merge(products, on="product_id", how="left", validate="many_to_one")
        .merge(customers, on="customer_id", how="left", validate="many_to_one")
    )

    # 4. 向量化計算營收，並預先建立純日期欄位避免互動時重複轉換
    sales["revenue"] = (
        sales["quantity"] * sales["unit_price"] * (1 - sales["discount_rate"])
    )
    sales["order_day"] = sales["order_date"].dt.normalize()
    return sales


def format_money(value: float) -> str:
    return f"NT${value:,.2f}"


def calc_metrics(df: pd.DataFrame) -> dict[str, float | int]:
    total_revenue = float(df["revenue"].sum()) if not df.empty else 0.0
    order_count = int(df["order_id"].nunique()) if not df.empty else 0
    customer_count = int(df["customer_id"].nunique()) if not df.empty else 0
    aver_order = (total_revenue / order_count) if order_count > 0 else 0.0
    return {
        "revenue": total_revenue,
        "orders": order_count,
        "customers": customer_count,
        "aov": aver_order,
    }


def format_pct_delta(current: float, previous: float) -> str | None:
    if previous <= 0:
        return None
    pct = ((current - previous) / previous) * 100
    return f"{pct:+.1f}%（較前一期）"


def horizontal_y_axis(title: str, fmt: str = ",.0f") -> alt.Axis:
    """讓 Y 軸標籤與軸標題都維持水平橫向排列。"""
    return alt.Axis(
        title=title,
        titleAngle=0,
        titleAlign="left",
        titleX=0,
        titleY=-10,
        labelAngle=0,
        format=fmt,
    )


def horizontal_x_axis(title: str, fmt: str = ",.0f") -> alt.Axis:
    """讓 X 軸標籤與軸標題維持水平橫向排列。"""
    return alt.Axis(
        title=title,
        titleAngle=0,
        labelAngle=0,
        format=fmt,
    )


def main() -> None:
    st.title("營運狀況儀表板")
    st.caption("合併資料計算結果")

    completed = load_data()

    # 側邊欄篩選（同步加入中文括號說明）
    st.sidebar.header("篩選條件")
    min_date = completed["order_day"].min().date()
    max_date = completed["order_day"].max().date()

    date_range = st.sidebar.date_input(
        "選擇訂單日期",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    raw_segments = sorted(completed["segment"].dropna().unique().tolist())
    raw_categories = sorted(completed["category"].dropna().unique().tolist())

    segment_options = [SEGMENT_LABELS.get(s, str(s)) for s in raw_segments]
    category_options = [CATEGORY_LABELS.get(c, str(c)) for c in raw_categories]

    selected_segment_labels = st.sidebar.multiselect(
        "客戶分群",
        options=segment_options,
        default=segment_options,
    )
    selected_category_labels = st.sidebar.multiselect(
        "商品類型",
        options=category_options,
        default=category_options,
    )

    selected_segments = [
        LABEL_TO_SEGMENT.get(lbl, lbl) for lbl in selected_segment_labels
    ]
    selected_categories = [
        LABEL_TO_CATEGORY.get(lbl, lbl) for lbl in selected_category_labels
    ]

    # 組合布林遮罩一次過濾
    mask = completed["segment"].isin(selected_segments) & completed["category"].isin(
        selected_categories
    )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        single_date = date_range[0] if isinstance(date_range, tuple) else date_range
        start_date = end_date = single_date

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    mask &= completed["order_day"].between(start_ts, end_ts)

    filtered = completed.loc[mask]
    if filtered.empty:
        st.warning("沒有篩選資料...")
        st.stop()

    # 計算等長的前一期區間，用於 KPI 同比／期別對比
    span_days = max((end_date - start_date).days + 1, 1)
    prev_end_date = start_date - pd.Timedelta(days=1)
    prev_start_date = prev_end_date - pd.Timedelta(days=span_days - 1)

    prev_mask = (
        completed["segment"].isin(selected_segments)
        & completed["category"].isin(selected_categories)
        & completed["order_day"].between(
            pd.Timestamp(prev_start_date), pd.Timestamp(prev_end_date)
        )
    )
    prev_df = completed.loc[prev_mask]

    cur_m = calc_metrics(filtered)
    prev_m = calc_metrics(prev_df)
    all_m = calc_metrics(completed)

    rev_share = (
        (cur_m["revenue"] / all_m["revenue"] * 100) if all_m["revenue"] > 0 else 0.0
    )
    ord_share = (
        (cur_m["orders"] / all_m["orders"] * 100) if all_m["orders"] > 0 else 0.0
    )
    cust_share = (
        (cur_m["customers"] / all_m["customers"] * 100)
        if all_m["customers"] > 0
        else 0.0
    )
    avg_orders_per_cust = (
        (cur_m["orders"] / cur_m["customers"]) if cur_m["customers"] > 0 else 0.0
    )

    # KPI 指標卡片（含前一期增減與全期佔比）
    a, b = st.columns(2)
    with a:
        st.metric(
            "總營收",
            format_money(cur_m["revenue"]),
            delta=format_pct_delta(cur_m["revenue"], prev_m["revenue"]),
        )
        st.caption(f"佔全期總營收：{rev_share:.1f}%")

    with b:
        st.metric(
            "訂單總數",
            f"{cur_m['orders']:,}",
            delta=format_pct_delta(cur_m["orders"], prev_m["orders"]),
        )
        st.caption(f"佔全期訂單數：{ord_share:.1f}%")

    c, d = st.columns(2)
    with c:
        st.metric(
            "總客量",
            f"{cur_m['customers']:,}",
            delta=format_pct_delta(cur_m["customers"], prev_m["customers"]),
        )
        st.caption(f"佔全期客量：{cust_share:.1f}%")

    with d:
        st.metric(
            "平均訂單金額",
            format_money(cur_m["aov"]),
            delta=format_pct_delta(cur_m["aov"], prev_m["aov"]),
        )
        st.caption(f"每位客戶平均下單：{avg_orders_per_cust:.1f} 筆")

    # 圖表區：營收趨勢 & 各類商品營收（X 軸與 Y 軸皆維持橫向）
    left, right = st.columns(2)
    with left:
        st.subheader("營收趨勢")
        daily_df = (
            filtered.groupby("order_day", as_index=False, observed=True)["revenue"]
            .sum()
            .sort_values("order_day")
        )
        trend_chart = (
            alt.Chart(daily_df)
            .mark_line(color=ACCENT_PRIMARY, strokeWidth=2.4)
            .encode(
                x=alt.X(
                    "order_day:T",
                    axis=alt.Axis(title="日期", labelAngle=0, titleAngle=0, format="%Y/%m"),
                ),
                y=alt.Y("revenue:Q", axis=horizontal_y_axis("營收")),
                tooltip=[
                    alt.Tooltip("order_day:T", title="日期", format="%Y-%m-%d"),
                    alt.Tooltip("revenue:Q", title="營收 (NT$)", format=",.2f"),
                ],
            )
            .properties(height=300)
            .configure_view(stroke=None)
        )
        st.altair_chart(trend_chart, use_container_width=True)

    with right:
        st.subheader("各類商品營收")
        cat_temp = filtered.copy()
        cat_temp["商品類別"] = cat_temp["category"].map(
            lambda x: CATEGORY_LABELS.get(str(x), str(x))
        )
        category_df = (
            cat_temp.groupby("商品類別", as_index=False, observed=True)["revenue"]
            .sum()
            .sort_values("revenue", ascending=False)
        )
        cat_chart = (
            alt.Chart(category_df)
            .mark_bar(cornerRadiusEnd=6, color=AESTHETIC_PALETTE[0])
            .encode(
                x=alt.X("revenue:Q", axis=horizontal_x_axis("營收")),
                y=alt.Y(
                    "商品類別:N",
                    sort="-x",
                    axis=alt.Axis(
                        title="商品類別",
                        titleAngle=0,
                        titleAlign="left",
                        titleX=0,
                        titleY=-10,
                        labelAngle=0,
                        labelLimit=240,
                    ),
                ),
                tooltip=[
                    alt.Tooltip("商品類別:N", title="商品類別"),
                    alt.Tooltip("revenue:Q", title="營收 (NT$)", format=",.2f"),
                ],
            )
            .properties(height=300)
            .configure_view(stroke=None)
        )
        st.altair_chart(cat_chart, use_container_width=True)

    # 客群分析：摘要 + 營收與客單對比圖表 + 明細表
    st.subheader("客群分析")
    segment_summary = (
        filtered.groupby("segment", as_index=False, observed=True)
        .agg(
            訂單數=("order_id", "nunique"),
            顧客數=("customer_id", "nunique"),
            營收=("revenue", "sum"),
        )
    )
    total_seg_rev = segment_summary["營收"].sum()
    segment_summary["營收佔比(%)"] = segment_summary["營收"].apply(
        lambda r: (r / total_seg_rev * 100) if total_seg_rev > 0 else 0.0
    )
    segment_summary["平均訂單金額"] = segment_summary.apply(
        lambda r: (r["營收"] / r["訂單數"]) if r["訂單數"] > 0 else 0.0,
        axis=1,
    )
    segment_summary["每位顧客平均消費"] = segment_summary.apply(
        lambda r: (r["營收"] / r["顧客數"]) if r["顧客數"] > 0 else 0.0,
        axis=1,
    )
    segment_summary["客群"] = segment_summary["segment"].map(
        lambda s: SEGMENT_LABELS.get(str(s), str(s))
    )

    order_rank = {"new": 0, "growth": 1, "vip": 2}
    segment_summary["_rank"] = segment_summary["segment"].map(
        lambda s: order_rank.get(str(s), 99)
    )
    segment_summary = segment_summary.sort_values("_rank").drop(columns=["_rank"])

    top_rev_row = segment_summary.sort_values("營收", ascending=False).iloc[0]
    top_aov_row = segment_summary.sort_values("平均訂單金額", ascending=False).iloc[0]

    st.info(
        f"摘要：目前營收主力為 **{top_rev_row['客群']}**（營收 `{format_money(top_rev_row['營收'])}`、佔比 `{top_rev_row['營收佔比(%)']:.1f}%`）；"
        f"平均訂單金額最高為 **{top_aov_row['客群']}**（`{format_money(top_aov_row['平均訂單金額'])}`）。"
    )

    seg_left, seg_right = st.columns(2)
    with seg_left:
        st.caption("各客群營收對比")
        seg_rev_chart = (
            alt.Chart(segment_summary)
            .mark_bar(cornerRadiusEnd=6, color=ACCENT_PRIMARY)
            .encode(
                x=alt.X("營收:Q", axis=horizontal_x_axis("營收")),
                y=alt.Y(
                    "客群:N",
                    sort=None,
                    axis=alt.Axis(
                        title="客戶分群",
                        titleAngle=0,
                        titleAlign="left",
                        titleX=0,
                        titleY=-10,
                        labelAngle=0,
                        labelLimit=200,
                    ),
                ),
                tooltip=[
                    alt.Tooltip("客群:N", title="客群"),
                    alt.Tooltip("營收:Q", title="營收 (NT$)", format=",.2f"),
                    alt.Tooltip("營收佔比(%):Q", title="營收佔比 (%)", format=".1f"),
                ],
            )
            .properties(height=280)
            .configure_view(stroke=None)
        )
        st.altair_chart(seg_rev_chart, use_container_width=True)

    with seg_right:
        st.caption("各客群平均訂單金額 vs. 每位顧客平均消費")
        melted_seg = segment_summary.melt(
            id_vars=["客群"],
            value_vars=["平均訂單金額", "每位顧客平均消費"],
            var_name="指標類型",
            value_name="金額",
        )
        seg_aov_chart = (
            alt.Chart(melted_seg)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("金額:Q", axis=horizontal_x_axis("金額 (NT$)")),
                y=alt.Y(
                    "客群:N",
                    sort=None,
                    axis=alt.Axis(
                        title="客戶分群",
                        titleAngle=0,
                        titleAlign="left",
                        titleX=0,
                        titleY=-10,
                        labelAngle=0,
                        labelLimit=200,
                    ),
                ),
                yOffset="指標類型:N",
                color=alt.Color(
                    "指標類型:N",
                    title="指標類型",
                    scale=alt.Scale(
                        domain=["平均訂單金額", "每位顧客平均消費"],
                        range=[ACCENT_PRIMARY, ACCENT_SECONDARY],
                    ),
                ),
                tooltip=[
                    alt.Tooltip("客群:N", title="客群"),
                    alt.Tooltip("指標類型:N", title="指標類型"),
                    alt.Tooltip("金額:Q", title="金額 (NT$)", format=",.2f"),
                ],
            )
            .properties(height=280)
            .configure_view(stroke=None)
        )
        st.altair_chart(seg_aov_chart, use_container_width=True)

    display_cols = [
        "客群",
        "訂單數",
        "顧客數",
        "營收",
        "營收佔比(%)",
        "平均訂單金額",
        "每位顧客平均消費",
    ]
    st.dataframe(
        segment_summary[display_cols].style.format(
            {
                "訂單數": "{:,}",
                "顧客數": "{:,}",
                "營收": "NT${:,.2f}",
                "營收佔比(%)": "{:.1f}%",
                "平均訂單金額": "NT${:,.2f}",
                "每位顧客平均消費": "NT${:,.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
