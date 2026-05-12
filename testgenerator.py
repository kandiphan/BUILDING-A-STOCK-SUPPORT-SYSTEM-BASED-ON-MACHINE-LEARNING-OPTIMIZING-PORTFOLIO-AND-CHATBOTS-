from openai import OpenAI
import streamlit as st

# ===================== LLM SETUP =====================
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

MODEL_NAME = "llama-3.1-8b-instant"

def call_llm(prompt: str):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "Bạn là mô hình ngôn ngữ tuân thủ tuyệt đối định dạng và chỉ dùng dữ liệu trong CONTEXT."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=1500
    )
    return response.choices[0].message.content.strip()

# ===================== CONTEXT BUILDER (DÙNG CHUNG) =====================

def fnum(x, nd=3):
    return f"{x:.{nd}f}"

def fcap(x):
    return f"{x/1e9:,.0f} tỷ"

def inline(df, fields):
    rows = []
    for _, r in df.iterrows():
        parts = [r["ticker"]]
        for f in fields:
            if f in r:
                if f in ["Market_Cap", "BV"]:
                    parts.append(f"{f} {fcap(r[f])}")
                else:
                    parts.append(f"{f} {fnum(r[f])}")
        rows.append(" (" + ", ".join(parts) + ")")
    return " và ".join(rows)

    

def build_context(title, df, fields):
    return f"""
{title.upper()}:

{inline(df, fields)}
"""

# ===================== RECOMMENDATION =====================

def build_recommend_context(groups, industry):
    return f"""
NGÀNH: {industry}

TOP THEO SCORE:
{inline(groups["top_score"], ["Score", "Market_Cap"])}

TOP THEO MARKET CAP:
{inline(groups["top_cap"], ["Score", "Market_Cap"])}

CÂN BẰNG:
{inline(groups["best_balance"], ["Score", "Market_Cap"])}
"""

def ask_llm_recommend(context, industry):
    prompt = f"""
Bạn là chuyên gia phân tích đầu tư định lượng. 
CHỈ được sử dụng dữ liệu trong CONTEXT.

{context}

Yêu cầu:
- Viết đúng 3 đoạn phân tích + 1 đoạn kết luận.
- Không bullet, không tiêu đề.
- Mỗi mã phải kèm: Ticker (Score x.xxx, Market Cap y tỷ).
- Văn phong học thuật.
- Đoạn kết luận phải đưa ra cổ phiếu cụ thể được đánh giá là đáng để đầu tư, bắt buộc là cổ phiếu vừa thuộc nhóm vốn hóa lớn vừa có Score cao nhất trong nhóm này, thể hiện sự cân bằng giữa chất lượng doanh nghiệp, mức độ ổn định và tiềm năng sinh lời dài hạn.

Câu mở đầu đoạn 1:
"Dựa vào dữ liệu và mô hình đã sử dụng, ngành {industry} có:"
Đoạn 1:
Phân tích nhóm cổ phiếu có Score cao, nhấn mạnh đây là nhóm có tiềm năng tốt trong việc mang lại thu nhập cho nhà đầu tư. 

Đoạn 2:
Phân tích nhóm dẫn đầu về quy mô vốn hóa, làm rõ vai trò của các cổ phiếu này như trụ cột ngành, có thanh khoản tốt, biến động thấp và phù hợp với chiến lược đầu tư an toàn, dài hạn.

Đoạn 3 (Lưu ý):
Viết 1 -2 câu bám sát theo ý này:
- Các cổ phiếu có Score cao nhưng Market Cap thấp (Market Cap gọi là thấp nếu từ 100 đến dưới 1000 tỷ) có tiềm năng tăng trưởng tương đối cao nhưng đi kèm mức độ rủi ro lớn hơn do quy mô vốn hóa nhỏ, độ ổn định và thanh khoản hạn chế.
- Ngược lại, các cổ phiếu vừa có Score cao vừa thuộc nhóm vốn hóa lớn thể hiện sự vượt trội toàn diện, phản ánh chất lượng doanh nghiệp cao đi kèm với mức độ ổn định và khả năng chống chịu chu kỳ tốt hơn.

Đoạn kết luận (1–2 câu, không dài hơn):
Từ góc độ đầu tư bền vững, cổ phiếu đáng chú ý nhất là cổ phiếu thuộc nhóm dẫn đầu về quy mô vốn hóa (TOP THEO MARKET CAP, đã liệt kê ở đoạn 2) nhưng có Score cao nhất, thể hiện sự cân bằng giữa chất lượng doanh nghiệp, mức độ ổn định và tiềm năng sinh lời dài hạn.
"""
    return call_llm(prompt)

# ===================== COMPARISON =====================

def build_comparison_context(table):
    col_map = {
        "roa": "ROA",
        "de": "DE",
        "pb": "PB",
        "bv": "BV",                 # BV = tổng vốn CSH
        "eps": "EPS",
        "market_cap": "Market_Cap"
    }
    table = table.rename(columns={c: col_map[c] for c in table.columns if c in col_map})

    # Chuẩn hóa Market Cap về đồng
    if "Market_Cap" in table.columns:
        if table["Market_Cap"].max() < 1e7:   # đang là tỷ
            table["Market_Cap"] *= 1e9

    # Chuẩn hóa BV về đồng (nếu đang là tỷ)
    if "BV" in table.columns:
        if table["BV"].max() < 1e7:           # đang là tỷ
            table["BV"] *= 1e9

    fields = ["Score", "ROA", "DE", "PB", "BV","EPS", "Market_Cap"]
    return build_context("So sánh doanh nghiệp", table, fields)



def ask_llm_comparison(context, table):
    a, b = table.iloc[0]["ticker"], table.iloc[1]["ticker"]

    prompt = f"""
Bạn là chuyên gia phân tích tài chính.

CHỈ dùng số liệu trong CONTEXT.

{context}

Yêu cầu:
- 1 đoạn phân tích + 1 câu kết luận.
- Không bullet, không tiêu đề.
- Mỗi mã phải kèm đầy đủ:
  Ticker (Score, ROA, D/E, BV, P/B, Market Cap).
- Sau BV và Market Cap phải ghi đơn vị "tỷ"
Lưu ý về chỉ tiêu:
- Score phản ánh mức EPS mà doanh nghiệp có thể đạt được dựa trên cấu trúc tài chính hiện tại, so với mặt bằng thị trường.
- ROA phản ánh hiệu quả sinh lời trên tài sản.
- EPS phản ánh lợi nhuận trên mỗi cổ phiếu.
- Không đánh đồng ROA hoặc EPS với Score.
- Yếu tố Score và Market Cap khá quan trọng trong việc quyết định xem doanh nghiệp nào đáng ưu tiên đầu tư hơn, nhưng cũng phải kèm với các chỉ số khác cũng phải ở mức ổn, không quá xấu.

Câu mở đầu:
"Dựa trên số liệu tài chính, có thể so sánh {a} và {b} như sau:"

Phải nêu rõ:
- So sánh Score (chất lượng tổng thể)
- So sánh ROA (hiệu quả sinh lời)
- So sánh D/E (mức độ rủi ro tài chính)
- So sánh P/B (mức độ định giá)
- So sánh BV (quy mô tài sản)
- So sánh EPS (lợi nhuận trên mỗi cổ phiếu)


Câu kết luận:
 Tổng hợp lại, cổ phiếu đáng ưu tiên đầu tư hơn là ..., vì ...

"""
    return call_llm(prompt)

# ===================== RANKING =====================

def build_ranking_context(table, industry, factor):
    # Chuẩn hóa tên cột
    col_map = {
        "roa": "ROA",
        "de": "DE",
        "pb": "PB",
        "bv": "BV",
        "eps": "EPS",
        "market_cap": "Market_Cap"
    }
    table = table.rename(columns={c: col_map[c] for c in table.columns if c in col_map})

    return build_context(
        f"Top {len(table)} cổ phiếu ngành {industry} theo {factor}",
        table,
        [factor]
    )


def ask_llm_ranking(context, industry, factor):
    prompt = f"""
Bạn là hệ thống báo cáo định lượng.

CHỈ sao chép và sắp xếp lại dữ liệu trong CONTEXT.

{context}

BẮT BUỘC ĐỊNH DẠNG (vi phạm là sai):
- Mỗi cổ phiếu chiếm đúng 1 dòng.
- Sau mỗi dòng phải có ký tự xuống dòng.
- Không được gộp nhiều mã trên cùng một dòng.

...

- Giữ nguyên đơn vị nếu có (ví dụ: tỷ).
- Không diễn giải.

Dòng cuối cùng:
Đây là toàn bộ nhóm dẫn đầu theo {factor} của ngành {industry}.
"""
    return call_llm(prompt)


# ===================== FINANCIAL REPORT =====================
def _normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    return s.lower().strip()


def get_value_by_keyword(series, keywords):
    """
    Version FIX:
    1. Ưu tiên match chính xác theo startswith (tránh nhầm dòng)
    2. Sau đó mới fallback contains keyword
    3. Chống lỗi truncate của vnstock (operating activi...)
    """
    if series is None:
        return 0

    # Chuẩn hóa index thành dict text -> value
    mapping = {str(idx): series[idx] for idx in series.index}

    # ===== PASS 1: match startswith (CHÍNH XÁC NHẤT) =====
    for col, value in mapping.items():
        col_norm = _normalize_text(col)
        for kw in keywords:
            kw_norm = _normalize_text(kw)
            if col_norm.startswith(kw_norm):
                return value

    # ===== PASS 2: match contains (fallback) =====
    for col, value in mapping.items():
        col_norm = _normalize_text(col)
        for kw in keywords:
            kw_norm = _normalize_text(kw)
            if kw_norm in col_norm:
                return value

    return 0


def get_cashflow_exact(series, target_starts):
    """
    Lấy đúng dòng cash flow để tránh:
    - Nhầm 'Profit/Loss from investing activities'
    - CFO bị = 0 do truncate
    """
    if series is None:
        return 0

    for col in series.index:
        col_norm = _normalize_text(col)
        for target in target_starts:
            if col_norm.startswith(_normalize_text(target)):
                return series[col]
    return 0


def build_financial_context(fin_data):
    year = fin_data["year"]

    bs_df = fin_data["balance_sheet"]
    is_df = fin_data["income_statement"]
    cf_df = fin_data["cash_flow"]

    bs = bs_df.iloc[0]
    is_ = is_df.iloc[0]
    cf = cf_df.iloc[0]

    # ===== BALANCE SHEET (AN TOÀN - KHÔNG NHẦM Bn.VND) =====
    total_assets = get_value_by_keyword(
        bs, ["TOTAL ASSETS"]
    )
    current_assets = get_value_by_keyword(
        bs, ["CURRENT ASSETS"]
    )
    long_term_assets = get_value_by_keyword(
        bs, ["LONG-TERM ASSETS"]
    )
    cash = get_value_by_keyword(
        bs, ["Cash and cash equivalents"]
    )
    short_inv = get_value_by_keyword(
        bs, ["Short-term investments"]
    )
    receivables = get_value_by_keyword(
        bs, ["Accounts receivable"]
    )
    inventory = get_value_by_keyword(
        bs, ["Inventories", "Net Inventories"]
    )
    liabilities = get_value_by_keyword(
        bs, ["LIABILITIES"]
    )
    equity = get_value_by_keyword(
        bs, ["OWNER'S EQUITY", "Owner", "Equity"]
    )

    # ===== INCOME STATEMENT (ƯU TIÊN NET SALES/SALES CHUẨN) =====
    revenue = get_value_by_keyword(
        is_, ["Net Sales", "Sales", "Revenue (Bn"]
    )
    pbt = get_value_by_keyword(
        is_, ["Profit before tax"]
    )
    net_profit = get_value_by_keyword(
        is_, ["Net Profit For the Year"]
    )

    # ===== CASH FLOW (FIX TRIỆT ĐỂ BUG CFO = 0 & CFI SAI) =====
    # Dùng match exact theo đầu chuỗi thay vì keyword mơ hồ
    cfo = get_cashflow_exact(
        cf,
        [
            "Net cash inflows/outflows from operating",
            "Net cash flows from operating"
        ]
    )

    cfi = get_cashflow_exact(
        cf,
        [
            "Net Cash Flows from Investing Activities"
        ]
    )

    cff = get_cashflow_exact(
        cf,
        [
            "Cash flows from financial activities"
        ]
    )

    net_cash_change = get_cashflow_exact(
        cf,
        [
            "Net increase/decrease in cash and cash equivalents"
        ]
    )

    # ===== VALIDATION CHỐNG DỮ LIỆU LỖI =====
    def safe_number(x):
        try:
            return float(x)
        except:
            return 0.0

    total_assets = safe_number(total_assets)
    equity = safe_number(equity)
    net_profit = safe_number(net_profit)

    # ===== TÍNH CHỈ SỐ BẰNG PYTHON (KHÔNG CHO LLM TÍNH) =====
    roe = net_profit / equity if equity != 0 else 0
    roa = net_profit / total_assets if total_assets != 0 else 0

    # ===== BẢNG GỐC (GIỮ NGUYÊN) =====
    bs_str = bs_df.to_string(index=False)
    is_str = is_df.to_string(index=False)
    cf_str = cf_df.to_string(index=False)

    return f"""
BÁO CÁO TÀI CHÍNH NĂM {year} (Đơn vị: VND)

QUY TẮC DỮ LIỆU QUAN TRỌNG:
- Nhãn (Bn. VND) từ vnstock nhưng GIÁ TRỊ THỰC TẾ là VND tuyệt đối
- Ví dụ: 88089621779862 = 88.089.621.779.862 VND (KHÔNG phải tỷ VND)
- Nghiêm cấm tự quy đổi sang tỷ VND
- Chỉ được sử dụng số liệu đã chuẩn hóa bên dưới

=== DỮ LIỆU CHUẨN (KHÔNG ĐƯỢC SUY DIỄN TỪ BẢNG) ===
Tổng tài sản: {int(total_assets)} VND
Tài sản ngắn hạn: {int(current_assets)} VND
Tài sản dài hạn: {int(long_term_assets)} VND

Tiền và tương đương tiền: {int(cash)} VND
Đầu tư ngắn hạn: {int(short_inv)} VND
Phải thu khách hàng: {int(receivables)} VND
Hàng tồn kho: {int(inventory)} VND

Nợ phải trả: {int(liabilities)} VND
Vốn chủ sở hữu: {int(equity)} VND

Doanh thu: {int(revenue)} VND
Lợi nhuận trước thuế: {int(pbt)} VND
Lợi nhuận sau thuế: {int(net_profit)} VND

CFO (Operating Cash Flow): {int(cfo)} VND
CFI (Investing Cash Flow): {int(cfi)} VND
CFF (Financing Cash Flow): {int(cff)} VND
Tăng/giảm tiền: {int(net_cash_change)} VND

=== CHỈ SỐ ĐÃ TÍNH SẴN (CẤM LLM TỰ TÍNH LẠI) ===
ROE = Net Profit / Equity = {roe:.6f} ({roe*100:.2f}%)
ROA = Net Profit / Total Assets = {roa:.6f} ({roa*100:.2f}%)


"""
def ask_llm_financial(context, ticker, year):
    prompt = f"""
Bạn là chuyên gia phân tích báo cáo tài chính doanh nghiệp Việt Nam (chuẩn CFA-style).

Dữ liệu báo cáo tài chính của {ticker} năm {year}:
{context}

QUY TẮC CỰC KỲ QUAN TRỌNG:
1. Chỉ được sử dụng số liệu có trong bảng đã cung cấp.
2. Được phép tính thêm các tỷ lệ tài chính (ratio) nếu công thức xuất phát từ số liệu trong bảng.
3. Mỗi tỷ lệ tự tính phải:
   - Nêu rõ công thức
   - Nêu rõ số liệu thay thế
   - Không được bịa chỉ tiêu không tồn tại
4. KHÔNG được tự tạo ROE/ROA nếu dữ liệu đầu vào không đủ.
5. Không suy đoán, không bịa số, không lấy kiến thức bên ngoài.

QUY TẮC ĐƠN VỊ (RẤT QUAN TRỌNG):
- Nếu nguồn ghi: (Bn. VND) nhưng giá trị là số rất lớn (ví dụ: 88089621779862)
=> Hiểu đó là VND thực tế, KHÔNG phải tỷ VND.
- Giữ nguyên đơn vị VND, không tự đổi sang tỷ nếu không được yêu cầu.

CÁCH VIẾT (BẮT BUỘC):
- Phải trích dẫn số liệu trực tiếp từ bảng
- Dùng văn phong:
  "Từ bảng cân đối kế toán, có thể thấy..."
  "Từ báo cáo kết quả kinh doanh..."
  "Từ báo cáo lưu chuyển tiền tệ..."
- Không chỉ liệt kê, phải phân tích có lập luận dựa trên số

CẤU TRÚC PHÂN TÍCH:

1. Cấu trúc tài sản và nguồn vốn
- Trích số: Tổng tài sản, Nợ phải trả, Vốn chủ sở hữu
- Tính thêm:
  + Tỷ lệ Nợ / Tổng tài sản = Nợ phải trả / Tổng tài sản
  + Equity ratio = Vốn chủ sở hữu / Tổng tài sản
- Giải thích ý nghĩa tài chính

2. Hiệu quả kinh doanh (Income Statement)
- Trích: Doanh thu, Lợi nhuận trước thuế, Lợi nhuận sau thuế
- Tính thêm:
  + Biên lợi nhuận ròng = LNST / Doanh thu
- Phân tích khả năng sinh lời dựa trên số liệu

3. Chất lượng dòng tiền
- Trích: CFO, CFI, CFF
- Tính thêm:
  + Tỷ lệ CFO / LNST (nếu có LNST)
- Đánh giá chất lượng lợi nhuận (cash vs profit)

4. Đánh giá sức khỏe tài chính tổng thể
- Tổng hợp cấu trúc vốn + lợi nhuận + dòng tiền
- Viết phân tích có chiều sâu, không khô khan
- Tránh nhận xét chung chung kiểu "tốt" nếu không có số liệu hỗ trợ

VĂN PHONG MONG MUỐN:
Giống báo cáo phân tích của công ty chứng khoán (SSI, VCBS, HSC), có dẫn số liệu và lập luận logic.

Bắt đầu phân tích:
"""
    return call_llm(prompt)











