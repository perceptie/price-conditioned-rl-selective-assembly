"""Editable workflow at the manuscript's double-column width. Export with LibreOffice and Poppler."""
from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import run
from pptx import Presentation
from pptx.util import Mm, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.dml.color import RGBColor
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls

base = Path(__file__).resolve().parents[1]
out = base/'out'
out.mkdir(exist_ok=True)
deck = Presentation()
deck.slide_width,deck.slide_height=Mm(174),Mm(85)
slide = deck.slides.add_slide(deck.slide_layouts[6])
ink,blue,orange,green='1E303E','105E84','AB501C','087861'
grey='526671'
rgb=RGBColor.from_string

def label(x,y,w,h,t,col=ink,bold=False,pt=8.7,align=PP_ALIGN.CENTER):
    obj=slide.shapes.add_textbox(Mm(x),Mm(y),Mm(w),Mm(h))
    obj.name=t
    tf=obj.text_frame
    tf.word_wrap=False
    tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
    tf.vertical_anchor=MSO_ANCHOR.MIDDLE
    p=tf.paragraphs[0]
    p.alignment=align
    p.space_before=p.space_after=0
    r=p.add_run()
    r.text=t
    r.font.name='Arial'
    r.font.size=Pt(pt)
    r.font.bold=bold
    r.font.color.rgb=rgb(col)

def node(x,y,w,h,t,detail,col=blue):
    obj=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,Mm(x),Mm(y),Mm(w),Mm(h))
    obj.name='Frame for '+t
    obj.shadow.inherit=False
    obj.fill.solid()
    obj.fill.fore_color.rgb=rgb({blue:'EFF6FA',orange:'FCF5EF',green:'EEF7F4',grey:'F4F6F7'}[col])
    obj.line.color.rgb=rgb(col)
    obj.line.width=Pt(.75)
    label(x,y+h/2-4.3,w,4,t,col,True,9)
    label(x,y+h/2+.2,w,4,detail)

def arrow(x,y,x2,y2,col=grey,head=True):
    shape=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Mm(x),Mm(y),Mm(x2),Mm(y2))
    shape.line.color.rgb=rgb(col)
    shape.line.width=Pt(1)
    if head:
        shape.line._get_or_add_ln().append(parse_xml('<a:tailEnd '+nsdecls('a')+' type="triangle" w="sm" len="med"/>'))

label(1,0,170,6,'a   Training on isolated orders',ink,True,10,PP_ALIGN.LEFT)
node(1,7,36,13,'Simulate orders','Vary read limits',grey)
node(44,7,37,13,'Sample prices','Fixed or changing',orange)
node(88,7,40,13,'Learn by PPO','Reward less fees',blue)
node(135,7,38,13,'Freeze five fits','No line rollouts',blue)
for x in [37,81,128]:arrow(x,13.5,x+6.7,13.5)
label(1,23,100,6,'b   Control at a production event',ink,True,10,PP_ALIGN.LEFT)
arrow(154,20,154,25,blue,False)
arrow(154,25,63,25,blue,False)
arrow(63,25,63,42.6,blue)
label(76,25.5,62,5,'Frozen weights',blue)
node(1,32,37,13,'Order record','28 features',grey)
node(1,55,37,13,'Station prices','Feedback or fixed',orange)
node(45,43,36,14,'Evaluate order','Logits and value')
node(90,32,38,13,'Choose action','Gate at q ≥ 0.85')
node(90,55,38,13,'Rank request','Value per service')
node(137,43,36,14,'Dispatch','Next free server',green)
arrow(38,38.5,44.8,46.5)
arrow(38,61.5,44.8,53.5,orange)
arrow(81,46.5,89.8,38.5,blue)
arrow(81,53.5,89.8,61.5,blue)
arrow(109,45,109,54.8,blue)
label(110,47.5,25,5,'Request',blue)
arrow(128,38.5,136.8,46.5,green)
arrow(128,61.5,136.8,53.5,green)
arrow(155,57,155,75,orange,False)
arrow(155,75,19.5,75,orange,False)
arrow(19.5,75,19.5,68.2,orange)
label(27,69,120,5,'Feedback uses elapsed busy time and waiting requests',orange)
label(1,78,172,5,'After service, update the order record. Score conformance from hidden deviations after welding.',ink)
deck.core_properties.author='Zixi Wang and Weimin Wu'
deck.core_properties.title='Learning and deploying the inspection policy'
dest=out/'F3.pptx'
deck.save(dest)
with TemporaryDirectory() as profile:
    run(['soffice','-env:UserInstallation='+Path(profile).as_uri(),'--headless','--convert-to','pdf','--outdir',out,dest],check=True)
run(['pdftoppm','-r','600','-singlefile','-png',out/'F3.pdf',out/'F3'],check=True)
run(['pdftocairo','-svg',out/'F3.pdf',out/'F3.svg'],check=True)
