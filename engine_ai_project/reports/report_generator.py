from pathlib import Path
import json
from datetime import datetime
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def _read_json(path: Path):
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def build_report(cfg: dict, out_dir: Path):
    report_dir = out_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    table_dir = out_dir / "tables"
    opt_dir = out_dir / "optimization"
    sens_dir = out_dir / "sensitivity"

    leaderboard = _read_json(table_dir / "model_leaderboard.json")
    sensitivity_exists = (
        (sens_dir / "permutation_importance_all_targets.csv").exists()
        or any(sens_dir.glob("permutation_importance_*.csv"))
        or any(sens_dir.glob("sobol_*.csv"))
        or any(sens_dir.glob("morris_*.csv"))
        or any(sens_dir.glob("fast_*.csv"))
    )

    # Word 报告
    doc = Document()
    doc.add_heading("甲醇/柴油双燃料发动机智能优化报告", level=1)
    doc.add_paragraph(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    doc.add_heading("1. 数据说明", level=2)
    doc.add_paragraph(f"数据文件: {cfg['data']['file_path']}")
    doc.add_heading("2. 最优模型与精度", level=2)
    if leaderboard:
        for k, v in leaderboard.items():
            doc.add_paragraph(f"{k} => R2={v['R2']:.4f}, RMSE={v['RMSE']:.4f}, MAE={v['MAE']:.4f}, MAPE={v['MAPE']:.2f}%")
    else:
        doc.add_paragraph("未发现训练结果，请先运行 --train。")

    doc.add_heading("3. 敏感性分析结论", level=2)
    if sensitivity_exists:
        doc.add_paragraph("已完成 Sobol/Morris/FAST/SHAP/Permutation/PDP/ICE 分析，详见输出图表。")
    else:
        doc.add_paragraph("未发现敏感性分析结果，请先运行 --sensitivity。")

    doc.add_heading("4. 最优参数推荐", level=2)
    if (opt_dir / "top10_recommendations.csv").exists():
        doc.add_paragraph("已输出 TOP10 参数组合与 Knee Point，详见 optimization 文件夹。")
    else:
        doc.add_paragraph("未发现优化结果，请先运行 --optimize。")

    doc.add_heading("5. 工程意义分析", level=2)
    doc.add_paragraph("建议优先采用 Knee Point 对应参数进行台架验证，可在 BTE 与 BSFC/NOx/CO 间取得平衡。")
    doc.save(report_dir / "engine_ai_report.docx")

    # PDF 报告
    pdf_path = report_dir / "engine_ai_report.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=A4)
    t = c.beginText(40, 800)
    t.textLine("Engine AI Optimization Report")
    t.textLine(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    t.textLine(f"Dataset: {cfg['data']['file_path']}")
    t.textLine("Check DOCX for full Chinese report details.")
    c.drawText(t)
    c.showPage()
    c.save()
