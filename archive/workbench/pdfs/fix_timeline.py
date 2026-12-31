import pymupdf as f
src='/home/pce118/Downloads/pickviz_v2_final.pdf'
out='reports/pdfs/pickviz_v2_final_fixed.pdf'
d=f.open(src); p=d[-1]
r=f.Rect(61,127,534,337)
p.add_redact_annot(r,fill=(1,1,1)); p.apply_redactions()
blue=(.12,.35,.54); teal=(.06,.47,.55); orange=(.88,.43,.16); ink=(.17,.23,.31); grid=(.86,.89,.92)
def text(x,y,s,size=7.4,color=ink,bold=False):
 p.insert_text((x,y),s,fontsize=size,fontname='hebo' if bold else 'helv',color=color)
def centered(x,y,s,size=7.4,color=ink,bold=False):
 font='hebo' if bold else 'helv'; w=f.get_text_length(s,fontname=font,fontsize=size); text(x-w/2,y,s,size,color,bold)
centered(298,141,'Version 2 Timeline | December 28, 2026 - January 31, 2027',9,blue,True)
x0=199; x1=515; scale=(x1-x0)/34
for off,label in [(0,'Dec 28'),(7,'Jan 4'),(14,'Jan 11'),(21,'Jan 18'),(28,'Jan 25'),(34,'Jan 31')]:
 x=x0+off*scale
 p.draw_line((x,160),(x,294),color=grid,width=.5)
 centered(x,305,label,7,blue)
rows=[('200-Rally Blind Holdout',0,11,'Dec 28 - Jan 8',blue),('Fence-View Player Retrain',4,15,'Jan 1 - 12',blue),('3D X-Ray Gameplay View',9,19,'Jan 6 - 16',teal),('TensorRT FP16 Engine Export',14,23,'Jan 11 - 20',teal),('Live Ring-Buffer & WebRTC',18,27,'Jan 15 - 24',teal),('Club Pilot & Final Testing',24,34,'Jan 21 - 31',orange)]
for i,(label,start,end,dates,c) in enumerate(rows):
 y=164+i*22
 text(68,y+10,label,7.2)
 left=x0+start*scale; right=x0+end*scale
 p.draw_rect(f.Rect(left,y,right,y+14),color=None,fill=c)
 centered((left+right)/2,y+10,dates,7,(1,1,1),True)
p.draw_line((x1,160),(x1,294),color=(.8,.12,.12),width=1,dashes='[3 2] 0')
text(447,155,'Deadline: Jan 31',7,(.8,.12,.12),True)
for x,label,c in [(173,'Immediate (P0)',blue),(278,'Core V2 Build',teal),(378,'Testing & Pilot',orange)]:
 p.draw_rect(f.Rect(x,320,x+12,326),color=None,fill=c); text(x+17,326,label,7)
d.save(out,garbage=4,deflate=True)
check=f.open(out)
assert len(check)==20
original=f.open(src)
for i in range(19):
 assert original[i].get_pixmap().samples==check[i].get_pixmap().samples, i
check[-1].get_pixmap(matrix=f.Matrix(2,2)).save('archive/workbench/pdfs/timeline-after.png')
print(out, '- 20 pages; first 19 pages visually unchanged')
