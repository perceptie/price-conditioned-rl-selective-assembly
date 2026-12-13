"""Build the native, editable mechanisms at a physical width of 160 mm.

Run with no arguments for all three figures, or with a subset, e.g. F1 F4.
Use --rendered to read fresh Blender outputs from out/scene/renders.
Only the rendered workcell parts are bitmaps. Shape names and native groups
expose the diagram in the PowerPoint selection pane.
"""
from pathlib import Path
from datetime import datetime
from io import BytesIO
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from subprocess import run
from shutil import which
import sys, re
from pptx import Presentation
from pptx.util import Mm, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.dml.color import RGBColor
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls

root=Path(__file__).resolve().parents[1]
out=root/'out'
renders=(out/'scene' if '--rendered' in sys.argv[1:] else root)/'renders'
src=out/'editable'
src.mkdir(parents=True,exist_ok=True)
ink,mid,edge,pale,white='183044','4E6577','B4C6D4','ECF2F6','FFFFFF'
blue,teal,orange,purple='1966AB','007F78','BE5216','745399'
ice,foam,cream,lilac='DFEEFC','D8F1EC','FFE8D6','EDE6F5'
slate='74899D'
station=(teal,blue,purple)
tint=(foam,ice,lilac)
rgb=RGBColor.from_string
def start(height,title):
    global deck,slide,shapes
    deck=Presentation()
    deck.slide_width,deck.slide_height=Mm(160),Mm(height)
    slide=deck.slides.add_slide(deck.slide_layouts[6])
    shapes=slide.shapes
    prop=deck.core_properties
    prop.title=title
    prop.author='Zixi Wang and Weimin Wu'
    prop.last_modified_by=prop.author
    prop.comments=''
    prop.created=prop.modified=datetime(2026,12,13)
    # The diagram is already sized for print. Do not downsample the images.
    deck._element.set('autoCompressPictures','0')
@contextmanager
def group(name):
    first=len(shapes)
    yield
    members=list(shapes)[first:]
    if len(members)>1:
        sh=shapes.add_group_shape(members)
        sh.name=name

def text(t,x,y,w,h=4.5,pt=8.6,col=ink,bold=False,align='c',italic=False):
    s=shapes.add_textbox(Mm(x),Mm(y),Mm(w),Mm(h))
    s.name=t
    tf=s.text_frame
    tf.word_wrap=False
    tf.auto_size=MSO_AUTO_SIZE.NONE
    tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
    tf.vertical_anchor=MSO_ANCHOR.MIDDLE
    p=tf.paragraphs[0]
    p.alignment={'c':PP_ALIGN.CENTER,'l':PP_ALIGN.LEFT,'r':PP_ALIGN.RIGHT}[align]
    p.space_before=p.space_after=Pt(0)
    r=p.add_run();r.text=t
    f=r.font;f.name='Arial';f.size=Pt(pt);f.bold=bold;f.italic=italic;f.color.rgb=rgb(col)
    return s

def shape(x,y,w,h,fill,stroke=None,lw=.55,kind=MSO_SHAPE.RECTANGLE,name='Segment'):
    s=shapes.add_shape(kind,Mm(x),Mm(y),Mm(w),Mm(h))
    s.name=name
    s.shadow.inherit=False
    if fill:
        s.fill.solid();s.fill.fore_color.rgb=rgb(fill)
    else:s.fill.background()
    if stroke:
        s.line.width=Pt(lw);s.line.color.rgb=rgb(stroke)
    else:s.line.fill.background()
    return s

def dot(x,y,r,c,stroke=None,lw=.55,name='Feature'):
    return shape(x-r,y-r,2*r,2*r,c,stroke,lw,MSO_SHAPE.OVAL,name)

def line(x,y,u,v,c=mid,lw=.75,head=False,dash=False,name='Link'):
    s=shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Mm(x),Mm(y),Mm(u),Mm(v))
    s.name=name
    s.line.color.rgb=rgb(c);s.line.width=Pt(lw)
    if dash:s.line.dash_style=MSO_LINE_DASH_STYLE.DASH
    if head:
        s.line._get_or_add_ln().append(parse_xml('<a:tailEnd '+nsdecls('a')+' type="triangle" w="med" len="med"/>'))
    s.shadow.inherit=False
    return s

def path(vertices,col=mid,lw=.8,arrow=True,dash=False):
    for i,(a,b) in enumerate(zip(vertices,vertices[1:])):
        line(*a,*b,col,lw,arrow and i==len(vertices)-2,dash)

def pic(name,x,y,w):
    obj=shapes.add_picture(str(renders/(name+'.png')),Mm(x),Mm(y),width=Mm(w))
    obj.name=name
    return obj

def title(t,x,y,w,col=ink):
    text(t,x,y,w,4.6,9.2,col,True,'l')
def point_label(t,x,y,col=ink):
    text(t,x,y,5,4.4,9.8,col,True,'l')

def finish(name):
    p=src/(name+'.pptx')
    mem=BytesIO()
    deck.save(mem)
    stamp=(2026,12,13,0,0,0)
    with ZipFile(mem) as z,ZipFile(p,'w') as clean:
        for entry in sorted(z.namelist()):
            zi=ZipInfo(entry,date_time=stamp)
            blob=z.read(entry)
            if entry.endswith('.xml'):
                blob=re.sub(rb'<a:effectRef idx="[1-9]\d*"',b'<a:effectRef idx="0"',blob)
                blob=re.sub(rb'<a:outerShdw\b.*?</a:outerShdw>',b'',blob,flags=re.S)
            clean.writestr(zi,blob,compress_type=ZIP_DEFLATED,compresslevel=9)
    office=which('soffice')
    if not office:
        raise SystemExit("LibreOffice is required for the PDF export. Add soffice to PATH.")
    with TemporaryDirectory() as profile:
        run([office,'-env:UserInstallation='+Path(profile).as_uri(),'--headless',
             '--convert-to','pdf:impress_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},"ReduceImageResolution":{"type":"boolean","value":"false"}}',
             '--outdir',str(out),str(p)],check=True)
    pdf=out/(name+'.pdf')
    run(['pdftoppm','-r','600','-singlefile','-png',pdf,out/name],check=True)
    run(['pdftocairo','-svg',pdf,out/(name+'.svg')],check=True)

def f1():
    start(68,'Shared inspection and irreversible installation')
    with group('a • Assembly equipment'):
        title('a   Shared assembly cell',.45,.15,80)
        pic('cell',.04,4.45,84.5)
    line(85.4,1.5,85.4,66.7,edge,.55)
    with group('b • Contact before and after installation'):
        title('b   Inspection',88,.15,35)
        title('c   Installation',126,.15,34)
        pic('Held',87.15,5.35,35.97)
        pic('Installed',123.26,5.35,35.97)
        line(137.75,7,137.75,15.25,orange,1.45,True)
    line(88.4,37.5,159.4,37.5,edge,.55)
    title('d   Reads per slot',88,39,43)
    text('Release score',135.1,39,24.9,4.6,8.6,ink,True)
    for j in range(4):
        text(str(j+1),88.57+11.63*j,44.4,10.25,4.0,8.3,mid)
    for k,counts in enumerate(((1,5,5,5),(2,5,5,4))):
        with group('d • Allocation '+str(counts)):
            y=50+9.35*k
            for j,n in enumerate(counts):
                x=88.57+j*11.63
                shape(x,y,10.25,6.65,pale,None,name='Slot '+str(j+1))
                for i in range(n):
                    highlight=(k==0 and j==3 and i==4) or (k==1 and j==0 and i==1)
                    shape(x+1.06+1.73*i,y+.93,1.2,4.79,'E17B17' if highlight else blue,None,name='Reallocated read' if highlight else 'Read')
            text(('q < 0.815','q > 0.881')[k],135.5,y,23.6,6.65,9.2,(orange,teal)[k],True)
    finish('F1')

def model_stack(x,y,w=27,h=22):
    with group('Five independent fits'):
        for j in (4,3,2,1,0):
            shape(x+j*1.26,y-j*1.05,w,h,'F3F8FC' if not j else white,
                  blue if j==0 else '93B8D8',.65,name='Network '+str(1+j))
        yl=[y+h*k/5 for k in (1,2,3,4)]
        xl=[x+w*k for k in (.25,.75)]
        for a in yl:
            for b in yl: line(xl[0],a,xl[1],b,'98B9D4',.45)
        for xx in xl:
            for yy in yl:dot(xx,yy,min(h/11.5,1.27),blue,white,.5,'Hidden unit')

def fees(x,y,horizontal=True):
    with group('Read, install, replace, weld'):
        for i,j in enumerate((0,1,1,2)):
            shape(x+i*4.75 if horizontal else x,y if horizontal else y+i*3.2,
                  4.24 if horizontal else 3.9,3.45 if horizontal else 2.74,station[j],None,name='Nominal fee')
def f4():
    start(80,'The controller at a production event')
    title('Order state',.55,0,29)
    title('Frozen ensemble',33,0,34)
    title('Decision',73.4,0,34)
    title('Station requests',114,0,41)
    for x,w in ((.6,26.8),(33,34.8),(73.5,34.9),(114,45.5)):
        line(x,5.35,x+w,5.35,edge,.56)
    with group('Local observation'):
        pic('Pallet',.1,7,23.4)
        text('28 features',.28,26.2,22.9,4.5,8.6)
        # Compact feature stream: five visible bands and a gap.
        for j,c in enumerate((mid,slate,edge,mid,'91A9BA',slate,mid)):
            shape(25.2,9.29+j*3.26,3.8,2.79,c,None,name='Feature band')
        line(29.4,19.1,37.14,19.1,blue,1,True)
    model_stack(37.7,13.78,24.7,21.76)
    text('2 × 128',36.87,36.12,26.36,4.32,8.6,mid)
    with group('Action branch'):
        path([(62.5,19.32),(70.15,19.32),(70.15,15.61),(74.51,15.61)],blue,.95)
        text('Masked logits',74.6,7.1,26.4,4.6,8.55,blue,True)
        # Scores are schematic. Infeasible actions are removed before argmax.
        for i in range(5):
            x=75.08+i*5.18
            shape(x,13.4,4.68,4.48,(blue,ice,'82B4DD',ice,'CBDDEE')[i],None,name='Logit')
            if i in (1,3):
                line(x+.85,14.15,x+3.76,17.18,mid,.78)
                line(x+.85,17.18,x+3.76,14.15,mid,.78)
        text('Action',76.35,19.34,20.14,4.21,8.55)
        line(101.54,15.64,105.56,15.64,blue,.9,True)
        path([(107.23,17.12),(107.23,24.35),(111.9,24.35)],blue,.88,False)
        dot(107.23,15.64,1.52,blue,white)
    with group('Priority branch'):
        path([(62.5,29.27),(70.15,29.27),(70.15,34.72),(74.51,34.72)],teal,.95)
        text('Priority',74.76,25.56,26.34,4.5,8.55,teal,True)
        text('Value',75,29.98,26,4.22,8.5)
        line(75.15,34.70,100.87,34.70,mid,.59)
        text('Est. service',74.84,35.2,26.67,4.57,8.5)
        path([(101.61,34.72),(107.22,34.72),(107.22,24.35),(111.9,24.35)],teal,.89,False)
        line(87.9,23.53,87.9,25.65,mid,.7,True)
        dot(107.22,34.72,1.35,teal)
        dot(107.22,24.35,1.02,ink)
    # Schematic queues. A release requests transfer first and welding after transfer.
    with group('Routed station requests'):
        line(111.9,12.18,111.9,37.43,mid,.77)
        for i,code in enumerate('ITW'):
            y=12.18+12.625*i
            line(111.9,y,115.9,y,mid,.75,True)
            text(code,116.2,y-2.15,4,4.3,9.2,station[i],True)
            for j in range(3):
                x=121.2+5.34*j
                shape(x,y-2.57,4.79,5.14,tint[i] if j!=2 else station[i],station[i],.48,name=code+' request')
            line(137.48,y,142.1,y,station[i],.87,True)
        pic('I',143.6,6.76,13.84)
        pic('T',144.6,18.88,12.6)
        pic('W',145.4,30.95,12.0)
    with group('Prices to network'):
        text('4 fees',.26,34.11,22.8,4.47,8.65,orange,True)
        fees(2.93,39.98)
        path([(22.42,41.62),(33.25,41.62),(33.25,30.63),(37.05,30.63)],orange,1.05)
        path([(12.2,55.39),(12.2,44.07)],orange,1.05)
        path([(12.2,49.6),(88.18,49.6),(88.18,40.43)],orange,.86)
        dot(12.2,49.6,.91,orange)
    # The lower lane is read right-to-left.
    with group('Feedback clock'):
        path([(151.52,44.65),(151.52,61.18),(141.3,61.18)],mid,.91,True,True)
        text('Busy',96.06,55.45,13.49,4.4,8.55,mid,False,'r')
        text('Waiting',92,62.44,17.55,4.4,8.55,mid,False,'r')
        for j,(offset,width) in enumerate(((0,6.4),(6.8,10.75),(20.21,7.47))):
            shape(112.29+offset,56.27,width,2.62,(slate,blue,slate)[j],None,name='Busy interval')
        path([(112.29,66),(118.7,66),(118.7,62.4),(129.96,62.4),(129.96,66),(139.98,66)],blue,.96,False)
        for x in (118.7,129.96):
            line(x,54.47,x,69,edge,.5,False,True)
        line(112.25,69.32,140.43,69.32,mid,.65,True)
        text('Event time',109.8,70.6,33.25,4.48,8.6,ink,True)
        line(91.05,61.27,82.87,61.27,mid,.87,True)
    with group('Reflected workload'):
        for i,(c,vals) in enumerate(zip(station,((.17,.08,.67,.94,.55,.21),(.01,.28,.18,.53,.33,0),(0,0,.1,0,0,0)))):
            path([(56.75+4.82*j,67.3-12.4*v) for j,v in enumerate(vals)],c,1.05,False)
        line(56.48,67.79,81.37,67.79,edge,.5)
        text('Workload + queue',52.76,70.6,33.37,4.45,8.6,ink,True)
        path([(54.55,61.2),(40.63,61.2)],orange,.95)
        text('Feedback',38.74,55.05,17.85,4.3,8.3,mid)
    with group('Station prices'):
        for i,c in enumerate(station):
            x=5.88+i*6.66
            h=(10,6,2.1)[i]
            shape(x-2.17,66.94-h,4.35,h,c,None,name='Price '+'ITW'[i])
        line(2.61,67.47,22.55,67.47,mid,.56)
        text('Station prices',.2,70.6,25.96,4.45,8.6,orange,True)
        line(38.74,61.24,24.19,61.24,orange,.95,True)
        dot(38.85,61.24,1.22,white,orange,.95)
        path([(38.85,69.32),(38.85,63.21)],purple,.75,True,True)
        text('Fixed prices',26.86,70.6,23.76,4.47,8.4,purple)
    finish('F4')

def f5():
    start(66,'Price sampling and training on individual orders')
    title('a   Station prices',.6,0,39)
    title('b   One training order',45.4,0,52)
    title('c   Policy fitting',110.6,0,45)
    for x,u in ((.6,39.5),(45.6,102.66),(110.61,159.35)):
        line(x,5.32,u,5.32,edge,.56)
    with group('Price box and its boundary strata'):
        def pt(a,b,c):
            return (6.75+20.6*a+8.2*b,34.22-6.3*b-14.92*c)
        for i in range(3):
            for a,b in ((1,1),(0,1),(1,0),(0,0)):
                s=[a,b]
                s.insert(i,0)
                v=pt(*s);s[i]=1
                line(*v,*pt(*s),edge if a+b else station[i],.7 if a+b else 1.19,False,a+b==1)
        for i in range(1,8):
            v=pt(*(int(bool((1<<j)&i)) for j in range(3)))
            dot(*v,.84,white,orange,.83,'Nonzero corner')
        dot(*pt(0,0,0),.99,ink,white,.48,'Origin')
        for i in range(3):
            for v in ((.28,.58,.74) if i==0 else (.35,.68)):
                u=[0,0,0];u[i]=v
                dot(*pt(*u),.65,station[i],None,name='Axis sample')
        for p in [(0,.7,.32),(.38,.37,0),(.73,0,.6),(.42,.55,.46),(.62,.67,.81),(.08,.76,.83),(.91,.51,.3)]:
            dot(*pt(*p),.72,'D77E3D',white,.36,'Sample')
        for j,(x,y) in enumerate(((26.1,35.02),(14.58,24.91),(2,16.13))):
            text('ITW'[j],x,y,4.04,4.3,8.7,station[j],True)
        text('Price support',7.03,7.03,28,4.6,8.62,mid)
    with group('Ramp for new draws'):
        text('Scale',.49,39.85,12.24,4.31,8.5,mid,True,'l')
        line(6.39,54.86,38.12,54.86,mid,.61,True)
        line(6.39,54.86,6.39,43.74,mid,.61,True)
        path([(6.39,54.81),(18.44,46.28),(36.58,46.28)],orange,1.16,False)
        line(18.44,46.44,18.44,55,edge,.53,False,True)
        text('1',1.94,44.03,3.76,4.48,8.25)
        for x,v in zip((6.39,18.44,36.58),('0','720','1799')):
            text(v,x-4.31,55.2,8.62,4.14,8.23,mid)
        text('Update',13.21,59.87,15,4.39,8.55,mid)
    line(38.19,22.79,43.09,22.79,orange,.89,True)
    with group('Piecewise constant prices'):
        # A feasible illustrative price path, in fractions of each station cap.
        xs=[49.53,59.23,68.93,78.63,88.33,98.03]
        text('Redraw',62.15,7.05,13.61,4.34,8.5,orange,True)
        line(xs[2],11.75,xs[2],33.68,orange,.62,False,True)
        for i,(lev1,lev2) in enumerate(((.85,.32),(.24,.81),(.68,.0))):
            y=17.86+7.49*i
            text('ITW'[i],44.41,y-5.19,3.78,4.24,8.6,station[i],True)
            line(xs[0],y,xs[-1],y,edge,.49)
            path([(xs[0],y-5.46*lev1),(xs[2],y-5.46*lev1),
                  (xs[2],y-5.46*lev2),(xs[-1],y-5.46*lev2)],station[i],1.16,False)
        for x in xs:
            line(x,34.22,x,35.54,mid,.6)
        line(xs[0],34.9,100.01,34.9,mid,.62,True)
        for j,a in enumerate(('Read','Read','Install','Read','Read')):
            x=xs[j]+4.86
            if j==2:
                line(x,35.98,x,38.43,blue,.82,True)
                shape(x-2.77,41,5.57,2.61,ice,blue,.66,name='Slot')
                shape(x-1.39,38.89,2.81,4.12,'F7B94E',None,name='Placed cell')
            else:
                shape(x-1.41,37.79,2.82,5.42,'F7B94E',None,name='Candidate')
                for s in (-1,1):
                    shape(x+s*3.05-.68,39.39,1.36,2.17,teal,None,name='Probe')
                    line(x+s*2.78,40.47,x+s*1.26,40.47,teal,.66)
            text(a,x-4.94,44.35,9.87,4.37,8.26,ink)

        for j,v in enumerate((.85,.85,.81,.32,.32)):
            x=xs[j]+2.91
            shape(x,56.07-6.04*v*(1.25 if j==2 else 1),3.9,6.04*v*(1.25 if j==2 else 1),blue if j==2 else teal,None,name='Charge')
        line(xs[0],56.39,xs[-1],56.39,edge,.54)
        text('Action fees',61.02,59.87,25.77,4.39,8.55,orange,True)
    with group('Warm start and reinforcement learning'):
        text('Unpriced fit',110.34,7.72,24.63,4.4,8.6,mid,True)
        text('Copy',144.68,7.71,12.44,4.42,8.6,purple,True)
        shape(116.36,14.25,12.54,6.65,ice,blue,.58,name='Initial weights')
        shape(144.45,14.25,12.54,6.65,lilac,purple,.58,name='Frozen teacher')
        for i,x in enumerate((116.36,144.45)):
            for j in range(4):
                shape(x+1.09+2.77*j,15.04,1.84,5.08,blue if i==0 else purple,None,name='Weights')
        line(129.94,17.58,143.53,17.58,purple,.79,True)
        line(122.62,21.54,122.62,31.06,blue,.94,True)
        path([(150.73,21.6),(150.73,36.35),(134.71,36.35)],purple,.83,True,True)
        text('Zero fee',133.25,24.24,16.05,4.23,8.32,purple)
        text('anchor',133.25,28.68,16.05,4.23,8.32,purple)
        shape(111.8,31.83,21.66,9.16,ice,blue,.78,name='PPO training')
        text('PPO',111.82,31.82,21.68,9.2,9.28,blue,True)
        path([(98.77,53.18),(105.63,53.18),(105.63,36.3),(111.23,36.3)],orange,.92)
        line(122.62,41.59,122.62,46.67,blue,.94,True)
        model_stack(113.6,51.74,18.02,12.34)
        text('Five fits',137.1,50.05,21.6,4.59,8.6,ink,True)
        text('Frozen',137.1,55.08,21.6,4.44,8.5,blue)
    finish('F5')

if __name__=='__main__':
    figs={'F1':f1,'F4':f4,'F5':f5}
    for name in [a for a in sys.argv[1:] if a!='--rendered'] or figs:
        figs[name]()
