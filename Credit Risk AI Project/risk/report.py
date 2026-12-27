from io import BytesIO
import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.chart import BarChart, Reference
from openpyxl.utils import get_column_letter

def export_report(df, metrics):
    df=df.copy()
    # Protect exported spreadsheets from formula injection in untrusted IDs/text.
    for c in df.select_dtypes(include=["object","string"]):
        df[c]=df[c].map(lambda v:"'"+v if isinstance(v,str) and v.startswith(("=","+","-","@")) else v)
    summary=pd.DataFrame({"Metric":["Loans","Outstanding balance (EUR)","Predicted EAD (EUR)","Average PD","Weighted ECL (EUR)","Stage 2 loans","Stage 3 loans","Anomaly flags"],
        "Value":[len(df),df.outstanding_balance.sum(),df.EAD.sum(),df.PD.mean(),df.ECL.sum(),(df.Stage==2).sum(),(df.Stage==3).sum(),df.anomaly.sum()]})
    scenarios=pd.DataFrame({"Scenario":["Optimistic","Baseline","Adverse","Severe"],
        "ECL (EUR)":[df["ECL_"+n].sum() for n in ["Optimistic","Baseline","Adverse","Severe"]]})
    buf=BytesIO()
    with pd.ExcelWriter(buf,engine="openpyxl") as writer:
        summary.to_excel(writer,sheet_name="Risk Summary",index=False)
        df.to_excel(writer,sheet_name="Portfolio",index=False)
        pd.DataFrame(metrics).to_excel(writer,sheet_name="Model Validation",index=False)
        scenarios.to_excel(writer,sheet_name="Stress Testing",index=False)
        pd.DataFrame({"Methodology":["Synthetic demo unless user supplies data","IFRS 9-inspired approximation; not a compliant bank model","Scenario assumptions illustrative; Severe excluded from weighted ECL","Anomaly flags require human review","All values in EUR; data are a snapshot"]}).to_excel(writer,sheet_name="Notes",index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes="A2";ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:
                cell.fill=PatternFill("solid",fgColor="17395C")
                cell.font=Font(name="Calibri",bold=True,color="FFFFFF");cell.alignment=Alignment(horizontal="left")
            for i,col in enumerate(ws.columns,1):
                name=str(col[0].value)
                ws.column_dimensions[get_column_letter(i)].width=min(70,max(15,len(name)+3))
                if ws.title=="Portfolio":
                    fmt="0.00%" if name in ["PD","LGD","ecl_rate"] else '#,##0.00' if name.startswith("ECL") or name in ["EAD","outstanding_balance"] else None
                    if fmt:
                        for cell in list(col)[1:]:cell.number_format=fmt
            ws.sheet_view.showGridLines=False
        summary_ws=writer.book["Risk Summary"]
        for cell in ["B3","B4","B6"]: summary_ws[cell].number_format='#,##0.00 "EUR"'
        summary_ws["B5"].number_format="0.00%"
        ws=writer.book["Stress Testing"]; chart=BarChart();chart.title="Scenario expected credit losses";chart.y_axis.title="EUR"
        chart.add_data(Reference(ws,min_col=2,max_col=2,min_row=1,max_row=5),titles_from_data=True)
        chart.set_categories(Reference(ws,min_col=1,min_row=2,max_row=5));ws.add_chart(chart,"D2")
    return buf.getvalue()
