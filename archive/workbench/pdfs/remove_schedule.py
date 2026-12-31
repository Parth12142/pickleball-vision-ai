import pymupdf as f
src='reports/pdfs/pickviz_v2_no_timeline_chart.pdf'
d=f.open(src); p=d[-1]
# Remove the existing deadline sentence and schedule table.
p.add_redact_annot(f.Rect(48,94,550,114),fill=(1,1,1))
p.add_redact_annot(f.Rect(48,125,550,322),fill=(1,1,1))
p.apply_redactions()
p.insert_text((50,107),'Approximate completion date: 31st January 2027.',fontname='helv',fontsize=10,color=(.12,.35,.54))
# Move the conclusion up into the space previously occupied by the table.
snapshot=f.open(); snapshot.insert_pdf(d,from_page=19,to_page=19)
p.add_redact_annot(f.Rect(48,325,550,425),fill=(1,1,1)); p.apply_redactions()
p.show_pdf_page(f.Rect(48,133,550,233),snapshot,0,clip=f.Rect(48,325,550,425))
out='reports/pdfs/pickviz_v2_completion_date.pdf'
d.save(out,garbage=4,deflate=True)
c=f.open(out)
assert len(c)==20
assert 'Approximate completion date: 31st January 2027.' in c[-1].get_text()
assert 'Holdout Evaluation' not in c[-1].get_text()
c[-1].get_pixmap(matrix=f.Matrix(1.3,1.3)).save('archive/workbench/pdfs/completion-date.png')
print(out)
