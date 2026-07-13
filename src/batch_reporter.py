import json
from fpdf import FPDF
from pathlib import Path
import datetime
import math

class BatchPestReport(FPDF):
    def header(self):
        self.set_fill_color(15, 23, 42) # slate-900
        self.rect(0, 0, 210, 30, 'F')
        self.set_font('helvetica', 'B', 18)
        self.set_text_color(255, 255, 255)
        self.cell(0, 15, 'AgroPest AI — Batch Analysis Report', ln=True, align='C')
        self.set_font('helvetica', 'I', 10)
        self.cell(0, 5, 'Consolidated Field Monitoring Summary', ln=True, align='C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('helvetica', 'I', 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 10, f'Page {self.page_no()} | Industrial Report', align='C')

def generate_batch_report(results: list, output_pdf: str):
    pdf = BatchPestReport()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()
    
    total = len(results)
    alerts = sum(1 for r in results if r.get('alert', False))
    healthy = sum(1 for r in results if r.get('predicted_class') == 'Healthy')
    pests = total - healthy
    infestation_rate = (pests / total) * 100 if total > 0 else 0
    
    # ── Summary Dashboard ────────────────────────────────────────────────────
    pdf.set_font('helvetica', 'B', 14)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 10, '1. Executive Summary', ln=True)
    pdf.ln(5)
    
    # Stats Grid (Draw rectangles as cards)
    pdf.set_font('helvetica', '', 11)
    
    col_w = 45
    pdf.set_fill_color(248, 250, 252) # slate-50
    
    # Row 1
    pdf.cell(col_w, 20, f'Total Samples: {total}', 1, 0, 'C', 1)
    pdf.cell(col_w, 20, f'Healthy: {healthy}', 1, 0, 'C', 1)
    
    # Infestation (Red if high)
    if infestation_rate > 20: pdf.set_text_color(220, 38, 38)
    pdf.cell(col_w, 20, f'Infestations: {pests}', 1, 0, 'C', 1)
    pdf.set_text_color(30, 41, 59)
    
    # Rate
    pdf.cell(col_w, 20, f'Rate: {infestation_rate:.1f}%', 1, 1, 'C', 1)
    pdf.ln(10)
    
    # ── Detailed Results Table ───────────────────────────────────────────────
    pdf.set_font('helvetica', 'B', 14)
    pdf.cell(0, 10, '2. Sample Catalog', ln=True)
    pdf.ln(5)
    
    # Table Header
    pdf.set_font('helvetica', 'B', 10)
    pdf.set_fill_color(241, 245, 249)
    pdf.cell(80, 8, 'Filename', 1, 0, 'C', 1)
    pdf.cell(40, 8, 'Status', 1, 0, 'C', 1)
    pdf.cell(30, 8, 'Conf.', 1, 0, 'C', 1)
    pdf.cell(30, 8, 'Severity', 1, 1, 'C', 1)
    
    pdf.set_font('helvetica', '', 9)
    for res in results:
        fname = res.get('image', 'N/A')
        p_class = res.get('predicted_class', 'N/A')
        conf = f"{res.get('confidence', 0)*100:.1f}%"
        sev = res.get('severity', 'None')
        
        pdf.cell(80, 7, fname[:40], 1, 0, 'L')
        
        # Color status
        if p_class != 'Healthy':
            pdf.set_text_color(220, 38, 38)
            pdf.set_font('helvetica', 'B', 9)
        
        pdf.cell(40, 7, p_class, 1, 0, 'C')
        pdf.set_text_color(0, 0, 0)
        pdf.set_font('helvetica', '', 9)
        
        pdf.cell(30, 7, conf, 1, 0, 'C')
        pdf.cell(30, 7, sev, 1, 1, 'C')
        
    pdf.output(output_pdf)
    print(f"✅ Batch PDF report generated: {output_pdf}")

if __name__ == "__main__":
    # Test stub
    mock_results = [
        {"image": "leaf1.jpg", "predicted_class": "Healthy", "confidence": 0.99, "severity": "None", "alert": False},
        {"image": "leaf2.jpg", "predicted_class": "Spider_Mite", "confidence": 0.92, "severity": "High", "alert": True},
    ]
    out = Path("outputs/batch_summary.pdf")
    generate_batch_report(mock_results, str(out))
