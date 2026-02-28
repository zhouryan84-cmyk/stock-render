import os
import json
import math
import traceback
from datetime import datetime, timedelta

import requests
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder="static")
CORS(app)

DEEPSEEK_API = "https://api.deepseek.com/v1/chat/completions"

# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────

def clean_df(df, n=20):
    """把 DataFrame 转成 JSON 安全的 list"""
    records = df.head(n).to_dict("records")
    result = []
    for r in records:
        clean = {}
        for k, v in r.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                clean[str(k)] = None
            elif hasattr(v, "item"):          # numpy scalar
                clean[str(k)] = v.item()
            elif hasattr(v, "isoformat"):     # datetime
                clean[str(k)] = v.isoformat()
            else:
                clean[str(k)] = v
        result.append(clean)
    return result


def find_code(stock_input):
    """根据名称或代码查找股票代码和名称"""
    import akshare as ak
    all_stocks = ak.stock_info_a_code_name()
    # 精确名称
    m = all_stocks[all_stocks["name"] == stock_input]
    if not m.empty:
        return str(m.iloc[0]["code"]), m.iloc[0]["name"]
    # 模糊名称
    m = all_stocks[all_stocks["name"].str.contains(stock_input, na=False)]
    if not m.empty:
        return str(m.iloc[0]["code"]), m.iloc[0]["name"]
    # 代码精确
    m = all_stocks[all_stocks["code"] == stock_input]
    if not m.empty:
        return str(m.iloc[0]["code"]), m.iloc[0]["name"]
    # 代码模糊
    m = all_stocks[all_stocks["code"].str.contains(stock_input, na=False)]
    if not m.empty:
        return str(m.iloc[0]["code"]), m.iloc[0]["name"]
    return None, stock_input


def fetch_stock_data(stock_input):
    """从 AkShare 拉取多维度真实数据"""
    import akshare as ak

    result = {"input": stock_input, "errors": []}

    # 1. 代码查找
    try:
        code, name = find_code(stock_input)
        if not code:
            result["errors"].append("未找到股票代码，请检查输入")
            return result
        result["code"] = code
        result["name"] = name
    except Exception as e:
        result["errors"].append(f"代码查找失败: {e}")
        # 如果是6位数字就直接当代码用
        if stock_input.isdigit() and len(stock_input) == 6:
            code, name = stock_input, stock_input
            result["code"] = code
            result["name"] = name
        else:
            return result

    # 2. 个股基本信息（市值、PE、PB 等）
    try:
        info = ak.stock_individual_info_em(symbol=code)
        result["basic_info"] = clean_df(info, 30)
    except Exception as e:
        result["errors"].append(f"基本信息: {e}")

    # 3. 近期新闻（东方财富）
    try:
        news = ak.stock_news_em(symbol=code)
        result["news"] = clean_df(news, 10)
    except Exception as e:
        result["errors"].append(f"新闻: {e}")

    # 4. 研究报告（东方财富研报中心）
    try:
        reports = ak.stock_research_report_em(symbol=name)
        result["research_reports"] = clean_df(reports, 8)
    except Exception as e:
        result["errors"].append(f"研报: {e}")

    # 5. 近90日K线价格
    try:
        end   = datetime.now().strftime("%Y%m%d")
        start = (datetime.now() - timedelta(days=90)).strftime("%Y%m%d")
        hist  = ak.stock_zh_a_hist(symbol=code, period="daily",
                                   start_date=start, end_date=end, adjust="qfq")
        result["price_history"] = clean_df(hist, 90)
    except Exception as e:
        result["errors"].append(f"K线数据: {e}")

    # 6. 财务摘要（同花顺）
    try:
        fin = ak.stock_financial_abstract_ths(symbol=code, indicator="按年度")
        result["financial"] = clean_df(fin, 4)
    except Exception as e:
        result["errors"].append(f"财务数据: {e}")

    # 7. 个股资金流向（近10日）
    try:
        flow = ak.stock_individual_fund_flow(stock=code, market="sh" if code.startswith("6") else "sz")
        result["fund_flow"] = clean_df(flow, 10)
    except Exception as e:
        result["errors"].append(f"资金流向: {e}")

    return result


def build_prompt(sd):
    """把 AkShare 数据组装成结构化提示词"""
    lines = [
        f"以下是从 AkShare 实时获取的【{sd.get('name', sd['input'])}】（{sd.get('code','N/A')}）最新真实数据，",
        f"请基于这些数据生成深度投资分析报告。当前日期：{datetime.now().strftime('%Y年%m月%d日')}\n"
    ]

    # 基本信息
    if sd.get("basic_info"):
        lines.append("### 基本信息（来源：东方财富）")
        for row in sd["basic_info"]:
            lines.append(f"- {row.get('item','')}: {row.get('value','')}")
        lines.append("")

    # 价格数据
    ph = sd.get("price_history", [])
    if ph:
        latest, oldest = ph[-1], ph[0]
        lines.append("### 近期价格（来源：东方财富，前复权）")
        lines.append(f"- 最新收盘价: {latest.get('收盘','N/A')} 元  日期: {latest.get('日期','')}")
        lines.append(f"- 90日前收盘: {oldest.get('收盘','N/A')} 元  日期: {oldest.get('日期','')}")
        try:
            chg = (float(latest["收盘"]) - float(oldest["收盘"])) / float(oldest["收盘"]) * 100
            lines.append(f"- 近90日涨跌幅: {chg:+.2f}%")
        except Exception:
            pass
        lines.append(f"- 最新成交额: {latest.get('成交额','N/A')}")
        lines.append(f"- 最新换手率: {latest.get('换手率','N/A')}%")
        lines.append("")

    # 资金流向
    ff = sd.get("fund_flow", [])
    if ff:
        lines.append("### 近期资金流向（来源：东方财富）")
        for row in ff[:5]:
            lines.append(f"- {row.get('日期','')}: 主力净流入 {row.get('主力净流入','N/A')} 元")
        lines.append("")

    # 新闻
    if sd.get("news"):
        lines.append("### 近期新闻资讯（来源：东方财富）")
        for n in sd["news"]:
            t = n.get("新闻标题") or n.get("title") or str(n)
            d = n.get("新闻时间") or n.get("date") or ""
            lines.append(f"- [{d}] {t}")
        lines.append("")

    # 研报
    if sd.get("research_reports"):
        lines.append("### 机构研究报告（来源：东方财富研报）")
        for r in sd["research_reports"]:
            title  = r.get("报告名称") or r.get("title") or ""
            org    = r.get("机构名称") or r.get("org") or ""
            rating = r.get("评级") or ""
            date   = r.get("发布时间") or r.get("date") or ""
            target = r.get("目标价") or ""
            tp = f" | 目标价: {target}" if target else ""
            lines.append(f"- [{date}] {org} | 评级: {rating}{tp} | {title}")
        lines.append("")

    # 财务
    if sd.get("financial"):
        lines.append("### 财务摘要（来源：同花顺，近3年）")
        for row in sd["financial"]:
            lines.append(f"- {json.dumps(row, ensure_ascii=False)}")
        lines.append("")

    # 未获取到的数据
    if sd.get("errors"):
        lines.append(f"### 数据缺失说明（以下请用已有知识补充）")
        for e in sd["errors"]:
            lines.append(f"- {e}")
        lines.append("")

    return "\n".join(lines)


# ─────────────────────────────────────────────
# DeepSeek 调用
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """你是一位顶级的中国A股买方研究分析师，擅长结合慧博投资分析平台、Wind、东方财富Choice等专业机构的研究方法，进行深度投资研究。

用户会提供从AkShare实时获取的真实市场数据（价格、新闻、研报、财务等），请基于真实数据生成专业分析报告。

报告必须包含以下七大板块：

---
📊 **一、股票基本信息**
引用真实数据：股票名称、代码、行业/板块、总市值、流通市值、PE/PB当前值及历史分位评估

---
📈 **二、近期行情分析**
- 基于真实K线数据量化描述近期走势（引用具体价格和涨跌幅数字）
- 结合新闻资讯逐条分析涨跌驱动因素
- 引用机构研报的具体评级、目标价和核心观点
- 资金流向分析（主力资金净流入/净流出趋势）

---
🏭 **三、主营产品价格追踪**（重点）
- 公司核心产品/服务的当前市场价格区间
- 与3个月前、6个月前、1年前相比的价格变化幅度（%）
- 产品价格影响因素：供需关系、原材料成本、竞争格局
- 未来价格趋势研判及对公司盈利的影响

---
🌏 **四、行业整体价格与景气度**（重点）
- 所在行业核心产品/原材料价格走势（引用具体数据）
- 上下游产业链价格传导机制分析
- 行业景气度现状与趋势（景气扩张/收缩/转折点）
- 国内外价格对比与价差变化
- 行业季节性规律与当前所处阶段

---
🏢 **五、公司基本面分析**
引用真实财务数据：营收、净利润、毛利率、净利率的3年趋势（带具体数字）
核心竞争优势、商业模式、市场份额、主要竞争对手对比

---
⚠️ **六、风险提示**（至少5条，要具体）
产品价格风险、竞争风险、政策风险、财务风险、宏观风险

---
💡 **七、投资建议**
- 综合评级（强烈推荐/推荐/中性/回避）
- 核心投资逻辑（2-3条）
- 基于当前PE/PB的合理目标价区间
- 建议买入价区间与止损参考位
- 关键催化剂清单（哪些事件发生后值得加仓）

---
数据引用规范：凡引用具体数字必须注明数据来源（如"据东方财富数据"），数据缺失时给出合理估算区间并注明为估算。
全程中文，专业客观，末尾附免责声明。"""


def call_deepseek(api_key, messages, timeout=120):
    resp = requests.post(
        DEEPSEEK_API,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"},
        json={"model": "deepseek-chat", "messages": messages,
              "temperature": 0.7, "max_tokens": 4096, "stream": False},
        timeout=timeout,
    )
    data = resp.json()
    if not resp.ok:
        raise Exception(data.get("error", {}).get("message", f"API错误 {resp.status_code}"))
    text = data["choices"][0]["message"]["content"]
    if not text:
        raise Exception("未获取到有效回复")
    return text


# ─────────────────────────────────────────────
# 路由
# ─────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/analyze", methods=["POST", "OPTIONS"])
def analyze():
    if request.method == "OPTIONS":
        return "", 200

    body    = request.get_json() or {}
    stock   = body.get("stock", "").strip()
    api_key = body.get("apiKey", "").strip()
    if not stock or not api_key:
        return jsonify({"error": "缺少参数 stock 或 apiKey"}), 400

    try:
        # Step 1: 从 AkShare 拉取真实数据
        sd = fetch_stock_data(stock)

        # Step 2: 组装提示词
        user_msg = build_prompt(sd)

        # Step 3: 调用 DeepSeek 生成报告
        report = call_deepseek(api_key, [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ])

        return jsonify({
            "result":      report,
            "stock_name":  sd.get("name", stock),
            "stock_code":  sd.get("code", ""),
            "data_badges": {
                "news":     len(sd.get("news", [])),
                "reports":  len(sd.get("research_reports", [])),
                "financial": "financial" in sd,
                "price":    "price_history" in sd,
                "fundflow": "fund_flow" in sd,
            },
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/chat", methods=["POST", "OPTIONS"])
def chat():
    if request.method == "OPTIONS":
        return "", 200

    body     = request.get_json() or {}
    api_key  = body.get("apiKey", "").strip()
    history  = body.get("history", [])
    question = body.get("question", "").strip()
    stock    = body.get("stock", "")
    if not api_key or not question:
        return jsonify({"error": "缺少参数"}), 400

    try:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT +
             f"\n\n当前分析的股票是【{stock}】。用户已收到完整分析报告，现在追问。请基于报告内容和你的专业知识针对性回答，引用具体数据。"},
            *history,
            {"role": "user", "content": question},
        ]
        result = call_deepseek(api_key, messages)
        return jsonify({"result": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
