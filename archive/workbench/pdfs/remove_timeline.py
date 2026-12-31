import pymupdf as f
src='reports/pdfs/pickviz_v2_final_fixed.pdf'
d=f.open(src); p=d[-1]
# Remove the chart, its frame and its caption, retaining the schedule table.
p.add_redact_annot(f.Rect(56,123,540,356),fill=(1,1,1))
p.apply_redactions()
out='reports/pdfs/pickviz_v2_no_timeline_chart.pdf'
d.save(out,garbage=4,deflate=True)
c=f.open(out)
assert len(c)==20
assert 'Holdout Evaluation' in c[-1].get_text()
c[-1].get_pixmap(matrix=f.Matrix(1.4,1.4)).save('archive/workbench/pdfs/timeline-removed.png')
print(out)
# Close the gap left by the removed chart.
layout=f.open(out)
q=layout[-1]
q.add_redact_annot(f.Rect(0,360,595.28,665),fill=(1,1,1)); q.apply_redactions()
q.show_pdf_page(f.Rect(0,125,595.28,430),c,19,clip=f.Rect(0,360,595.28,665))
layout.save(out+'.tmp',garbage=4,deflate=True)
import os
os.replace(out+'.tmp',out)
f.open(out)[-1].get_pixmap(matrix=f.Matrix(1.1,1.1)).save('archive/workbench/pdfs/timeline-removed.png')
