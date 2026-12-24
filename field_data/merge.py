from pathlib import Path
from pypdf import PdfReader,PdfWriter
d=Path(__file__).resolve().parent
a,b=[PdfReader(d/f'Original{i}.pdf').pages[0] for i in [8,9]]
assert list(a.mediabox)==list(b.mediabox)
w,h=float(a.mediabox.width),float(a.mediabox.height)
out=PdfWriter()
p=out.add_blank_page(width=w,height=2*h+12)
p.merge_translated_page(a,0,h+12)
p.merge_translated_page(b,0,0)
out.write(d/'Fig8.pdf')
