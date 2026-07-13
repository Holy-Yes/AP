import json
from fpdf import FPDF
from pathlib import Path
import datetime

class PestReport(FPDF):
    def header(self):
        self.set_fill_color(5, 11, 24)
        self.rect(0, 0, 210, 40, 'F')
        self.set_font('helvetica', 'B', 24)
        self.set_text_color(56, 189, 248) # #38bdf8
        self.cell(0, 20, 'AgroPest AI', ln=True, align='C')
        self.set_font('helvetica', 'I', 12)
        self.set_text_color(226, 232, 240)
        self.cell(0, 10, 'CNN Pest Detection Performance Report', ln=True, align='C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('helvetica', 'I', 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 10, f'Page {self.page_no()} | Generated on {datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}', align='C')

def generate_report(json_path, output_pdf, cm_path):
    with open(json_path) as f:
        data = json.load(f)
    
    metrics = data['metrics']
    classes = data['classes']
    split = data['split']
    epoch = data['epoch']

    pdf = PestReport()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    
    # Summary Section
    pdf.set_font('helvetica', 'B', 16)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 10, f'1. Execution Summary ({split.upper()} set)', ln=True)
    pdf.ln(5)
    
    pdf.set_font('helvetica', '', 12)
    pdf.cell(50, 8, 'Best Epoch:', 0)
    pdf.set_font('helvetica', 'B', 12)
    pdf.cell(0, 8, str(epoch), ln=True)
    
    pdf.set_font('helvetica', '', 12)
    pdf.cell(50, 8, 'Classes Detected:', 0)
    pdf.set_font('helvetica', 'B', 12)
    pdf.cell(0, 8, ', '.join(classes), ln=True)
    pdf.ln(10)

    # Metrics Section
    pdf.set_font('helvetica', 'B', 16)
    pdf.cell(0, 10, '2. Performance Metrics', ln=True)
    pdf.ln(5)
    
    # Metrics Table
    pdf.set_font('helvetica', 'B', 12)
    pdf.set_fill_color(241, 245, 249)
    pdf.cell(60, 10, 'Metric', 1, 0, 'C', 1)
    pdf.cell(60, 10, 'Value', 1, 1, 'C', 1)
    
    pdf.set_font('helvetica', '', 12)
    metric_list = [
        ('Accuracy', f"{metrics['accuracy']*100:.2f}%"),
        ('Precision (macro)', f"{metrics['precision_macro']*100:.2f}%"),
        ('Recall (macro)', f"{metrics['recall_macro']*100:.2f}%"),
        ('F1 Score', f"{metrics['f1_macro']:.4f}"),
        ('F2 Score', f"{metrics['f2_macro']:.4f}"),
        ('AUC-ROC', f"{metrics.get('auc_roc', 'N/A')}")
    ]
    
    for m_name, m_val in metric_list:
        pdf.cell(60, 10, m_name, 1, 0, 'L')
        # Highlight if it looks like overfitting/perfect
        if '100' in str(m_val) or (isinstance(m_val, float) and m_val >= 0.99):
             pdf.set_text_color(22, 163, 74) # Dark green
             pdf.set_font('helvetica', 'B', 12)
        
        pdf.cell(60, 10, str(m_val), 1, 1, 'C')
        pdf.set_text_color(0, 0, 0)
        pdf.set_font('helvetica', '', 12)
    
    pdf.ln(15)

    # Confusion Matrix Section
    pdf.set_font('helvetica', 'B', 16)
    pdf.cell(0, 10, '3. Confusion Matrix', ln=True)
    pdf.ln(5)
    
    if Path(cm_path).exists():
        pdf.image(cm_path, x=15, w=180)
    else:
        pdf.set_text_color(220, 38, 38)
        pdf.cell(0, 10, 'Confusion Matrix image not found.', ln=True)
        pdf.set_text_color(0, 0, 0)

    # Acceptance Section
    pdf.ln(10)
    pdf.set_font('helvetica', 'B', 16)
    pdf.cell(0, 10, '4. PRD Acceptance Check', ln=True)
    pdf.ln(5)
    
    pdf.set_font('helvetica', '', 12)
    acc_check = "PASSED" if metrics['accuracy'] >= 0.92 else "FAILED"
    rec_check = "PASSED" if metrics['recall_macro'] >= 0.88 else "FAILED"
    
    pdf.cell(80, 8, f'Accuracy Criteria (>= 92%):', 0)
    pdf.set_font('helvetica', 'B', 12)
    pdf.cell(0, 8, acc_check, ln=True)
    
    pdf.set_font('helvetica', '', 12)
    pdf.cell(80, 8, f'Recall Criteria (>= 88%):', 0)
    pdf.set_font('helvetica', 'B', 12)
    pdf.cell(0, 8, rec_check, ln=True)

    pdf.output(output_pdf)
    print(f"✅ Professional PDF report generated: {output_pdf}")

if __name__ == "__main__":
    out_dir = Path("outputs")
    json_path = out_dir / "evaluation_report_train.json"
    cm_path = out_dir / "confusion_matrix_train.png"
    pdf_path = out_dir / "pest_detection_report.pdf"
    
    if json_path.exists():
        generate_report(str(json_path), str(pdf_path), str(cm_path))
    else:
        print(f"❌ Error: {json_path} not found. Run evaluation first.")
