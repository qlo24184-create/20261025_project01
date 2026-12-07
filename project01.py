import pandas as pd
import streamlit as st
from pathlib import Path

DATA_DIR = Path(__file__).parent / 'data' / 'raw'

@st.cache_data
def load_data() -> pd.DataFrame:
    # 1. 只讀取必要欄位，並使用 pyarrow 加速讀取
    orders = pd.read_csv(
        DATA_DIR / "orders.csv",
        usecols=['order_id', 'customer_id', 'order_date', 'status'],
        parse_dates=['order_date'],
        engine="pyarrow"
    )
    # 2. 提早過濾已完成訂單，大幅減少後續 merge 規模
    orders = orders.loc[orders['status'] == 'completed', ['order_id', 'customer_id', 'order_date']]

    order_items = pd.read_csv(
        DATA_DIR / "order_items.csv",
        usecols=['order_id', 'product_id', 'quantity', 'unit_price', 'discount_rate'],
        engine="pyarrow"
    )
    products = pd.read_csv(
        DATA_DIR / "products.csv",
        usecols=['product_id', 'category'],
        dtype={'category': 'category'},  # 轉為 category 省記憶體並加速 groupby
        engine="pyarrow"
    )
    customers = pd.read_csv(
        DATA_DIR / "customers.csv",
        usecols=['customer_id', 'segment'],
        dtype={'segment': 'category'},
        engine="pyarrow"
    )

    # 3. 先用 inner join 過濾掉非 completed 訂單的明細
    sales = (
        order_items
        .merge(orders, on="order_id", how="inner", validate="many_to_one")
        .merge(products, on="product_id", how="left", validate="many_to_one")
        .merge(customers, on="customer_id", how="left", validate="many_to_one")
    )

    # 4. 向量化計算營收，並預先建立純日期欄位避免互動時重複轉換
    sales['revenue'] = sales['quantity'] * sales['unit_price'] * (1 - sales['discount_rate'])
    sales['order_day'] = sales['order_date'].dt.normalize()
    
    return sales


def format_money(value: float) -> str:
    return f"NT${value:,.2f}"


def main() -> None:
    st.title("營運狀況儀表板")
    st.caption("合併資料計算結果")

    completed = load_data()

    # 側邊欄篩選
    st.sidebar.header("篩選條件")
    min_date = completed['order_day'].min().date()
    max_date = completed['order_day'].max().date()
    date_range = st.sidebar.date_input(
        "選擇訂單日期",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    # 因為已是 category 型別，可直接取得 categories，速度極快
    segments = sorted(completed['segment'].cat.categories.tolist())
    categories = sorted(completed['category'].cat.categories.tolist())

    selected_segments = st.sidebar.multiselect('客戶分群', segments, default=segments)
    selected_categories = st.sidebar.multiselect('商品類型', categories, default=categories)

    # 組合布林遮罩一次過濾，減少中間產生多個 DataFrame 複本
    mask = (
        completed['segment'].isin(selected_segments) &
        completed['category'].isin(selected_categories)
    )
    if len(date_range) == 2:
        start_ts = pd.Timestamp(date_range[0])
        end_ts = pd.Timestamp(date_range[1])
        mask &= completed['order_day'].between(start_ts, end_ts)

    filtered = completed.loc[mask]

    if filtered.empty:
        st.warning("沒有篩選資料...")
        st.stop()

    # KPI 指標計算
    total_revenue = filtered['revenue'].sum()
    order_count = filtered['order_id'].nunique()
    customer_count = filtered['customer_id'].nunique()
    aver_order = total_revenue / order_count

    a, b = st.columns(2)
    a.metric("總營收", format_money(total_revenue))
    b.metric("訂單總數", f"{order_count:,}")

    c, d = st.columns(2)
    c.metric("總客量", f"{customer_count:,}")
    d.metric("平均訂單金額", format_money(aver_order))

    # 圖表區
    left, right = st.columns(2)
    with left:
        st.subheader("營收趨勢")
        daily_revenue = filtered.groupby('order_day', observed=True)['revenue'].sum()
        st.line_chart(daily_revenue, y_label="營收")

    with right:
        st.subheader("各類商品營收")
        category_revenue = (
            filtered.groupby('category', observed=True)['revenue']
            .sum()
            .sort_values(ascending=False)
        )
        st.bar_chart(category_revenue, y_label="營收")

    # 客群分析表
    st.subheader("客群分析")
    segment_summary = (
        filtered.groupby('segment', as_index=False, observed=True)
        .agg(
            訂單數=('order_id', 'nunique'),
            顧客數=('customer_id', 'nunique'),
            營收=('revenue', 'sum')
        )
        .sort_values('營收', ascending=False)
    )
    segment_summary['平均訂單金額'] = segment_summary['營收'] / segment_summary['訂單數']

    st.dataframe(
        segment_summary.style.format({
            '訂單數': '{:,}',
            '營收': '{:,.0f}',
            '平均訂單金額': '{:,.0f}'
        }),
        hide_index=True
    )


if __name__ == "__main__":
    main()


