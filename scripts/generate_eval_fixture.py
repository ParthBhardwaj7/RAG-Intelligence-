"""Generate the evaluation fixture PDF deterministically.

Creates `evaluation/dataset/aurora_report.pdf` — a fictional 10-page annual
report with one fact-cluster per page so retrieval ground truth (page numbers)
is exact by construction.

Usage: python scripts/generate_eval_fixture.py
"""

from __future__ import annotations

import pathlib

import fitz

DATASET_DIR = pathlib.Path(__file__).parent.parent / "evaluation" / "dataset"

PAGES: list[str] = [
    # 1 — cover
    "AURORA DYNAMICS\n2025 ANNUAL REPORT\nPublished January 2026\n\n"
    "This document contains forward-looking statements regarding Aurora "
    "Dynamics' financial condition and results of operations. These statements "
    "are based on current expectations and involve risks and uncertainties that "
    "could cause actual results to differ materially. Readers are cautioned not "
    "to place undue reliance on any forward-looking information contained in "
    "this report. The company undertakes no obligation to update such "
    "statements after the date of publication.",

    # 2 — company overview
    "Company Overview. Aurora Dynamics was founded in 2012 and is headquartered "
    "in Seattle, Washington. The company employs 4500 people across 14 offices "
    "worldwide. Our mission is to make industrial data useful for every team.\n\n"
    "Over the past decade the business has evolved from a single-product "
    "software vendor into a diversified data platform company serving "
    "manufacturing, logistics, and energy customers. The leadership team "
    "combines deep domain expertise with a track record of scaling enterprise "
    "software businesses. The board oversees a disciplined capital allocation "
    "framework that balances growth investment against profitability and cash "
    "generation.\n\n"
    "Culture and talent remain central to the operating model. Employee "
    "engagement surveys place the company in the top quartile of comparable "
    "technology employers. Voluntary attrition declined for the third "
    "consecutive year, and internal promotion rates for leadership roles "
    "reached 62 percent in 2025.",

    # 3 — financial highlights
    "Financial Highlights. In fiscal year 2025 the company reported total "
    "revenue of 4.2 billion dollars, an increase of 12 percent compared to "
    "fiscal 2024. Gross margin improved to 61 percent from 58 percent in the "
    "prior year.\n\n"
    "Revenue quality also improved. Recurring revenue represented 78 percent of "
    "the total, up four points year over year, reflecting the continued shift "
    "toward subscription and consumption-based commercial models. The average "
    "enterprise contract length extended to 27 months. Foreign exchange "
    "movements had a modest one-point headwind on reported growth, which would "
    "otherwise have reached 13 percent on a constant-currency basis.\n\n"
    "Balance sheet strength provides flexibility. Cash and short-term "
    "investments ended the year at 2.1 billion dollars against total debt of "
    "0.8 billion dollars. The company repurchased 400 million dollars of stock "
    "during the year while maintaining an investment-grade credit profile.",

    # 4 — revenue by segment
    "Revenue by Segment. The Cloud segment generated 2.4 billion dollars of "
    "revenue in 2025. The Devices segment contributed 1.1 billion dollars. The "
    "Services segment added 0.7 billion dollars. Cloud grew fastest at 18 "
    "percent year over year.\n\n"
    "Cloud momentum is driven by platform consumption. Active workloads on the "
    "platform grew 31 percent, and data processed per customer increased 24 "
    "percent as deployments expanded from pilot projects into production "
    "operations. The segment's gross margin expanded to 68 percent on "
    "infrastructure efficiency gains and improved utilisation.\n\n"
    "Devices remain strategically important as a distribution channel for the "
    "platform. Hardware refresh cycles shortened slightly, and attach rates for "
    "service contracts alongside device sales reached 71 percent. Services "
    "revenue grew 6 percent, supported by strong demand for implementation and "
    "training engagements.",

    # 5 — operating expenses
    "Operating Expenses. Research and development spending totalled 0.9 billion "
    "dollars in 2025. Selling, general and administrative expenses were 0.6 "
    "billion dollars. Marketing spend reached 0.4 billion dollars.\n\n"
    "Research investment concentrated on three areas: the next generation of "
    "the core platform, applied machine learning for anomaly detection, and "
    "edge runtime performance. The company filed 84 patents during the year, "
    "bringing the active portfolio to 410 granted patents.\n\n"
    "Sales efficiency improved despite the growth in absolute spend. The "
    "customer acquisition cost payback period shortened to 14 months from 17 "
    "months, aided by expanded partner-led distribution. General and "
    "administrative costs benefited from automation of back-office processes, "
    "holding growth below the rate of revenue expansion.",

    # 6 — profitability
    "Profitability. Net income for fiscal 2025 reached 540 million dollars. "
    "Diluted earnings per share were 2.15 dollars. Operating cash flow was 720 "
    "million dollars for the year.\n\n"
    "The effective tax rate declined to 21 percent from 24 percent, reflecting "
    "the full-year benefit of research and development tax credits in several "
    "jurisdictions. Interest income on the cash balance contributed 45 million "
    "dollars of other income. Free cash flow conversion remained healthy at 68 "
    "percent of net income.\n\n"
    "Capital returned to shareholders totalled 550 million dollars through the "
    "combination of share repurchases and a modest dividend initiated in the "
    "second quarter. Management remains committed to returning excess cash "
    "while preserving capacity for opportunistic investment.",

    # 7 — customers
    "Customers. Aurora Dynamics served 900 active enterprise accounts at the "
    "end of 2025, adding 120 new enterprise customers during the year. The "
    "annual customer churn rate held steady at 4 percent.\n\n"
    "Customer concentration continued to decline. The ten largest customers "
    "represented 14 percent of revenue, down from 18 percent two years ago. "
    "Net revenue retention among existing enterprise customers was 114 percent, "
    "driven by seat expansion and increased platform consumption rather than "
    "price increases.\n\n"
    "Customer satisfaction metrics strengthened. The net promoter score rose "
    "six points to 47, and the median time from contract signature to first "
    "production deployment fell to 38 days. The support organisation resolved "
    "92 percent of severity-one incidents within the contractual four-hour "
    "window.",

    # 8 — products
    "Products. The company offers three flagship products: Aurora Cloud, the "
    "core data platform; Aurora Edge, an on-premise appliance for latency-"
    "sensitive sites; and Aurora Insights, an analytics suite for business "
    "users.\n\n"
    "Aurora Cloud received four major releases during 2025, introducing "
    "streaming ingestion at a scale of two million events per second per "
    "tenant, fine-grained access controls, and a declarative configuration "
    "language. Aurora Edge gained support for disconnected operation with "
    "automatic reconciliation, a capability requested by manufacturing and "
    "maritime customers.\n\n"
    "Aurora Insights shipped a natural-language querying interface in beta, "
    "with general availability planned for the first half of 2026. Third-party "
    "integrations expanded to 85 connectors across industrial protocols, "
    "enterprise resource planning systems, and data warehouses.",

    # 9 — sustainability
    "Sustainability. Aurora Dynamics targets carbon neutrality across all "
    "operations by 2030. In 2025, 38 percent of the company's electricity came "
    "from renewable sources, up from 27 percent in 2024.\n\n"
    "Scope one and two emissions declined 19 percent year over year, primarily "
    "through data-centre efficiency projects and two long-term power purchase "
    "agreements. The company began measuring selected scope three categories, "
    "including purchased goods and business travel, and will publish a complete "
    "inventory in next year's report.\n\n"
    "Product-level sustainability efforts accelerated. Power consumption per "
    "Aurora Edge appliance fell 22 percent following a hardware revision, and "
    "the device take-back programme recovered 31 tonnes of hardware for "
    "refurbishment or recycling during the year.",

    # 10 — outlook
    "Outlook. For fiscal 2026 management guides total revenue between 4.7 and "
    "4.9 billion dollars. The company plans to open a new engineering office in "
    "Lisbon and to expand the Aurora Edge manufacturing line.\n\n"
    "Key investment priorities for 2026 include expanding the partner ecosystem "
    "in Europe and Asia, doubling the applied machine learning research group, "
    "and completing the migration of internal systems to the platform itself. "
    "Management expects gross margin to remain within a range of 61 to 63 "
    "percent as infrastructure investments moderate.\n\n"
    "Risks to the outlook include continued foreign exchange volatility, "
    "lengthening enterprise procurement cycles, and component supply "
    "constraints affecting the Devices segment. The company maintains scenario "
    "plans for each of these risks and considers the guidance range to reflect "
    "a balanced view of potential outcomes.",
]


def build_fixture_pdf(path: pathlib.Path) -> pathlib.Path:
    doc = fitz.open()
    for i, text in enumerate(PAGES):
        page = doc.new_page()
        page.insert_text((72, 60), f"Page {i + 1} of {len(PAGES)}", fontsize=9)
        page.insert_textbox(fitz.Rect(72, 100, 540, 760), text, fontsize=12)
    doc.set_metadata({"title": "Aurora Dynamics 2025 Annual Report", "author": "Aurora Dynamics"})
    doc.save(path)
    doc.close()
    return path


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    out = build_fixture_pdf(DATASET_DIR / "aurora_report.pdf")
    print(f"fixture written: {out}")


if __name__ == "__main__":
    main()
