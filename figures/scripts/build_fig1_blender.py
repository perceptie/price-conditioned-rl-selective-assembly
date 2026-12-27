"""Illustrative selective-assembly workcell. Run in Blender 5.2 with -b -P.
-- --draft  renders a small preview and leaves the editable scene untouched.
The operational model specifies resources and access, not the dimensions of this CAD layout.
"""
from pathlib import Path
import math, sys
from math import sin, cos, pi
import bpy, bmesh
from mathutils import Vector

root = Path(__file__).resolve().parents[1]
draft = '--draft' in sys.argv
target = root / 'out' / 'scene'
output = root / 'out/draft' if draft else target / 'renders'
output.mkdir(parents=True, exist_ok=True)
if not draft: (target/'src').mkdir(parents=True,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
world = bpy.data.worlds.new('Soft studio')
S = bpy.context.scene
S.world = world
if bpy.app.version<(5,0,0): world.use_nodes=True
world.node_tree.nodes.get('Background').inputs[0].default_value=(.80,.88,1,1)
world.node_tree.nodes.get('Background').inputs[1].default_value=.52
S.render.engine='CYCLES'
S.cycles.samples=5 if draft else 48
S.cycles.use_denoising=True
S.cycles.max_bounces=5
S.cycles.seed=11
S.render.film_transparent=True
S.view_settings.view_transform='Standard'
S.view_settings.look='None'
S.render.image_settings.file_format='PNG'
S.render.image_settings.color_mode='RGBA'
S.render.use_stamp_filename=False
S.render.use_stamp_date=False
S.render.resolution_percentage=100
S.view_settings.exposure=-.4

def paint(name,hexcode,metal=0.12,rough=.32):
    m=bpy.data.materials.new(name)
    c=[int(hexcode[i:i+2],16)/255 for i in (0,2,4)]
    rgba=tuple(x/12.92 if x<.04045 else ((x+.055)/1.055)**2.4 for x in c)+(1.,)
    m.diffuse_color=rgba
    if bpy.app.version<(5,0,0): m.use_nodes=True
    bs=m.node_tree.nodes.get('Principled BSDF')
    for k,val in (('Base Color',rgba),('Metallic',metal),('Roughness',rough)):
        bs.inputs[k].default_value=val
    return m

snow=paint('Porcelain','E9F2FA')
silver=paint('Anodized alloy','B4C7D4',.44,.33)
steel=paint('Ground steel','849EAF',.7,.24)
ink=paint('Graphite','1B3249',.25)
black=paint('End stop','15202D',.08,.46)
navy=paint('Frame','344D65',.25)
blue=paint('Robot','226CB2',.22)
lightblue=paint('Joint housing','589FDD',.28)
teal=paint('Probe','008D8A')
jade=paint('Cable','49C9C3',.16)
yellow=paint('Held cell','F09827',.25,.29)
cream=paint('Top insulation','FFCE65',.18)
copper=paint('Copper','DC7C37',.7,.28)
cellgrey=paint('Other cells','829EB6',.43,.25)
plum=paint('Welder','6B59A0',.2)
orange=paint('Tool spacer','E87927',.15)
protos={}
group=None
def collection(name):
    global group
    group=bpy.data.collections.new(name)
    S.collection.children.link(group)
    return group
def mesh(kind,dim,edge,material,n=48):
    key=(kind,tuple(round(i,5) for i in dim),round(edge,5),material.name,n)
    if key in protos:
        return protos[key]
    bm=bmesh.new()
    if kind=='cast':
        bmesh.ops.create_cube(bm,size=1)
        bmesh.ops.scale(bm,vec=Vector(dim),verts=list(bm.verts))
    else:
        bmesh.ops.create_cone(bm,cap_ends=True,cap_tris=False,segments=n,radius1=dim[0],radius2=dim[1],depth=dim[2])
    if edge:
        es=[e for e in bm.edges if e.calc_face_angle(0)>.33]
        bmesh.ops.bevel(bm,geom=es+list({v for e in es for v in e.verts}),offset=min(edge,.38*min(dim)),segments=4,affect='EDGES',clamp_overlap=True)
    bm.normal_update()
    data=bpy.data.meshes.new(material.name+' '+kind)
    bm.to_mesh(data)
    bm.free()
    data.materials.append(material)
    if kind!='cast' and n>=20:
        for f in data.polygons:
            if abs(f.normal.z)<.99: f.use_smooth=True
    protos[key]=data
    return data
def place(name,data,at,rotation=None):
    obj=bpy.data.objects.new(name,data)
    group.objects.link(obj)
    obj.location=Vector(at)
    if rotation is not None:
        obj.rotation_mode='QUATERNION'
        obj.rotation_quaternion=rotation
    return obj
def box(name,pos,dim,m,bev=.018):
    return place(name,mesh('cast',dim,bev,m),pos)
def shaft(name,p,q,r,m,bev=.008,n=48,top=None):
    p,q=Vector(p),Vector(q)
    d=q-p
    return place(name,mesh('turned',(r,r if top is None else top,d.length),bev,m,n),(p+q)*.5,d.to_track_quat('Z','Y'))
def disk(name,x,y,z,r,h,m,axis=2,bev=.006,n=48):
    c=Vector((x,y,z)); v=Vector((0,0,0)); v[axis]=h*.5
    return shaft(name,c-v,c+v,r,m,bev,n)
def link(name,a,b,w,t,m,bev=.04):
    a,b=Vector(a),Vector(b); d=b-a
    return place(name,mesh('cast',(w,t,d.length),bev,m),(a+b)*.5,d.to_track_quat('Z','Y'))
def hose(name,points,m,r=.024):
    d=bpy.data.curves.new(name,'CURVE')
    d.dimensions='3D'
    d.resolution_u=18
    d.bevel_depth=r
    d.bevel_resolution=4
    s=d.splines.new('BEZIER')
    s.bezier_points.add(len(points)-1)
    for p,x in zip(s.bezier_points,points):
        p.co=x
        p.handle_left_type=p.handle_right_type='AUTO'
    d.materials.append(m)
    place(name,d,(0,0,0))

# All positions are illustration units. Opposed gauge faces contact the x faces.
pitch=.372
y0=-.66
centres=(-2.24,0,2.24)
x0=-1.5*pitch
floor=.62
zheld=1.50
def cell(x,y,z,active=False):
    b,l=(yellow,cream) if active else (cellgrey,silver)
    box('Prismatic case',(x,y,z+.365),(.312,.91,.73),b,.028)
    box('Top gasket',(x,y,z+.711),(.319,.917,.023),ink,.008)
    box('Top plate',(x,y,z+.731),(.314,.911,.038),l,.011)
    box('Vent surround',(x,y,z+.751),(.172,.22,.006),steel,.002)
    box('Vent',(x,y,z+.756),(.115,.16,.009),ink,.003)
    for s in [-1,1]:
        box('Terminal insulator',(x,y+s*.307,z+.765),(.205,.186,.036),ink,.011)
        box('Terminal',(x,y+s*.307,z+.799),(.158,.134,.041),copper if s<0 else silver,.012)
        disk('Terminal stud',x,y+s*.307,z+.82,.043,.008,snow if s>0 else cream)
        for j in [-1,1]:
            box('Vertical seam',(x+j*.128,y+s*.455,z+.352),(.013,.006,.64),l,.003)
def tray(x,y,full=0,first=False):
    box('Docking shoe',(x,y,.445),(1.88,1.33,.108),ink,.026)
    box('Pallet',(x,y,.53),(1.885,1.35,.105),silver,.024)
    box('Pallet liner',(x,y,.594),(1.685,1.12,.052),navy,.014)
    for s in [-1,1]:
        for j in [-1,1]:
            disk('Locating socket',x+.86*s,y+.593*j,.589,.056,.02,ink)
            disk('Locator',x+.86*s,y+.593*j,.606,.036,.015,snow,n=6)
        box('Side cheek',(x+s*.764,y,.951),(.063,1.055,.672),silver,.015)
        for k in (-.32,0,.32):
            box('Side rib',(x+s*.798,y+k,.943),(.033,.06,.574),cellgrey,.008)
        box('Retainer',(x,y+s*.508,.729),(1.566,.061,.22),navy,.012)
        for k in range(5):
            box('Corner',(x+pitch*(k-2),y+s*.507,.958),(.067,.067,.653),silver,.009)
        for k in (-.714,.714):
            disk('Latch',x+k,y+s*.543,.749,.035,.015,steel,axis=1,n=8)
    for j in range(3):
        box('Partition',(x+(j-1)*pitch,y,.94),(.045,.972,.642),silver,.008)
    for i in range(4):
        cx=x+pitch*(i-1.5)
        if i<full:
            cell(cx,y,floor,first and i==0)
        else:
            for d in [-1,1]:
                box('Seat',(cx,y+d*.31,.627),(.256,.102,.014),steel,.004)

def metrology(x,y,z):
    for d in [-1,1]:
        c=x+d*.86
        # Slides are behind the jaws so that the two contact tips remain visible.
        box('Probe bridge',(c,.109,1.078),(.21,.205,1.65),navy,.025)
        box('Linear guide',(c,-.004,1.13),(.087,.035,1.52),steel,.012)
        box('Slide',(c,y+.244,z+.375),(.268,.808,.186),silver,.023)
        box('Sensor',(c,y,z+.375),(.462,.299,.29),teal,.032)
        box('Status light',(c,y-.151,z+.402),(.24,.01,.035),jade,.003)
        for offs in [-.17,.17]:
            disk('Sensor bolt',c+offs,y-.155,z+.355,.018,.013,ink,axis=1,n=6)
        def ram(a,b,r,mat):
            shaft('Gauge',(x+d*a,y,z+.375),(x+d*b,y,z+.375),r,mat)
        ram(.622,.665,.121,ink)
        ram(.395,.625,.083,silver)
        ram(.25,.451,.052,steel)
        ram(.19,.27,.032,navy)
        ram(.156,.198,.073,snow)
        hose('Gauge cable',[(c+d*.19,y,z+.38),(c+d*.293,y+.088,z+.416),(c+d*.26,-.16,z+.389),(c,.11,z+.315)],ink,.021)
def fingers(x,y,z):
    disk('Wrist',x,y,z+1.14,.19,.213,ink)
    disk('Flange',x,y,z+1.052,.22,.063,orange)
    box('Parallel gripper',(x,y,z+.948),(.37,1.173,.174),navy,.036)
    for d in [-1,1]:
        box('Jaw actuator',(x,y+d*.458,z+.919),(.344,.241,.164),steel,.02)
        box('Finger',(x,y+d*.512,z+.753),(.216,.092,.377),silver,.016)
        box('Pad',(x,y+d*.466,z+.651),(.21,.024,.162),black,.006)
        for a in [-1,1]:
            disk('Clamp screw',x+a*.066,y+d*.565,z+.763,.023,.02,ink,axis=1,n=8)

def robot():
    x,y=-2.10,.99
    for z,r,h,m in ((.464,.573,.39,navy),(.677,.52,.085,steel),(.802,.422,.16,blue),(.93,.366,.115,ink)):
        disk('Turret',x,y,z,r,h,m,bev=.023)
    for j in range(12):
        a=2*pi*j/12
        disk('Base stud',x+cos(a)*.47,y+sin(a)*.47,.735,.03,.033,ink,n=6)
    shoulder=(x,y,1.277)
    elbow=(-2.625,y,3.11)
    wrist=(x0,y,2.921)
    box('Turret yoke',(x,y,1.118),(.61,.626,.42),blue,.07)
    a,b,c=map(Vector,(shoulder,elbow,wrist))
    link('Arm casting',a,b,.495,.506,blue,.096)
    link('Forearm casting',b,c,.419,.46,blue,.086)
    # Front face inlays on the cast links
    for u,v,d in [(a,b,.274),(b,c,.242)]:
        w=(v-u).normalized()
        link('Cover',u+w*.286-Vector((0,d,0)),v-w*.286-Vector((0,d,0)),.265,.061,lightblue,.027)
    for i,(p,r) in enumerate(((a,.395),(b,.36),(c,.29))):
        px,py,pz=p
        for shift,h,rad,m in [(0,.694,1,blue),(-.345,.085,.85,ink),(-.383,.092,.762,snow),(-.434,.026,.442,steel),(-.46,.032,.318,navy)]:
            disk('Joint '+str(i),px,py+shift,pz,r*rad,h,m,1,bev=.019)
        for j in range(8):
            th=j*.25*pi
            disk('Cover bolt',px+r*.61*cos(th),py-.434,pz+r*.61*sin(th),.021,.021,navy,1,n=6)
    for y1,y2,r,m in ((.77,.354,.246,navy),(.384,.29,.261,steel),(.29,-.312,.207,blue),(-.312,-.389,.191,ink),(-.389,y0,.152,silver)):
        shaft('Rotary head',(x0,y1,2.921),(x0,y2,2.921),r,m,.019)
    box('Tool block',(x0,y0,2.889),(.383,.348,.415),blue,.068)
    disk('Tool axis',x0,y0-.175,2.903,.13,.059,snow,axis=1)
    disk('Tool axis',x0,y0-.203,2.903,.075,.032,ink,axis=1)
    hose('Power loom',[(x+.19,y+.19,1.14),(-2.185,y+.261,2.54),(-2.697,y+.24,3.46),(-1.786,y+.22,3.631),(x0,y+.124,3.116)],ink,.055)
    hose('Tool cable',[(x0-.09,y,3.08),(x0-.09,y-.486,3.356),(x0,y0,3.178),(x0,y0,3.06)],ink,.036)
    hose('Pilot tube',[(x0+.038,y,3.08),(x0+.038,y-.486,3.324),(x0+.097,y0,3.153),(x0+.102,y0,3.05)],jade,.021)
    fingers(x0,y0,zheld)

def weld(x,y):
    box('Rear bridge',(x,.67,1.474),(1.1,.468,2.354),navy,.061)
    for d in [-1,1]:
        box('Column channel',(x+d*.416,.413,1.477),(.156,.086,2.124),silver,.02)
        disk('Lead screw',x+d*.226,.351,1.423,.052,2.104,steel)
    box('Cantilever',(x,-.107,2.436),(1.236,1.656,.486),snow,.052)
    box('Cross slide',(x,-.929,2.431),(1.252,.104,.444),plum,.018)
    for shift in (-.11,.11):
        box('Traverse rail',(x,-.998,2.441+shift),(1.177,.036,.048),silver,.014)
    px=x-.168
    box('Welder head',(px,-1.134,2.334),(.49,.294,.605),navy,.028)
    box('Heat shroud',(px,-1.285,2.329),(.414,.039,.522),plum,.019)
    for i in range(4):
        box('Fin',(px,-1.311,2.423-.065*i),(.283,.02,.028),ink,.009)
    for h,r,z,m in ((.114,.206,1.999,steel),(.216,.139,1.855,ink),(.029,.161,1.769,orange)):
        disk('Weld tool',px,-1.093,z,r,h,m)
    shaft('Tip',(px,-1.093,1.484),(px,-1.093,1.75),.042,copper,.007,top=.138)
    for d in [-1,1]:
        hose('Coolant loop',[(px+d*.084,-1.124,2.565),(px+d*.154,-.969,2.961),(x+d*.295,.285,2.915),(x+d*.298,.435,2.633)],ink if d<0 else plum,.039)
    for z,r,m in ((2.77,.067,ink),(2.875,.053,jade),(2.99,.053,cream),(3.071,.055,ink)):
        disk('Signal tower',x+.473,.552,z,r,.106 if z<3 else .042,m)

def conveyor():
    box('Plinth',(0,.064,-.006),(6.865,3.436,.34),navy,.11)
    box('Deck',(0,.064,.188),(6.823,3.382,.155),silver,.062)
    box('Service gap',(0,y0,.261),(6.766,1.714,.08),ink,.037)
    for j in range(35):
        disk('Roller',(j-17)*.189,y0,.33,.085,1.53,steel,1)
    for d in [-1,1]:
        box('Guide',(0,y0+d*.786,.382),(6.818,.115,.188),navy,.015)
        box('Wear strip',(0,y0+d*.79,.482),(6.8,.099,.02),snow,.006)
        for i in range(-7,8):
            disk('Stud',i*.46,y0+d*.845,.387,.032,.02,silver,1,n=6)
    for x in centres:
        box('Front panel',(x,-1.658,-.006),(2.17,.069,.227),ink,.022)
        for i in range(3):
            box('Status strip',(x+i*.138-.138,-1.696,.006),(.111,.007,.041),jade if i<2 else steel,.003)
    for x in [-2.84,-1.56,1.56,2.84]:
        for y in [-1.262,1.333]:
            disk('Foot',x,y,-.229,.21,.119,black)
    # Feed cassette for unused candidates
    for x in [.31,.704,1.098]:
        box('Buffer seat',(x,.993,.343),(.373,1.029,.158),navy,.016)
        cell(x,.993,.422)

collection('Studio')
def light(name,at,power,size):
    l=bpy.data.lights.new(name,'AREA')
    l.shape='DISK';l.size=size;l.energy=power
    pos=Vector(at)
    return place(name,l,pos,(Vector((0,0,1.21))-pos).to_track_quat('-Z','Y'))
light('Key',(-3,-3.2,7.45),512,5.4)
light('Fill',(4.2,-4.56,4.64),297,4)
light('Rim',(1,4.42,5.1),489,3.4)
camdata=bpy.data.cameras.new('Orthographic')
camdata.type='ORTHO'
cam=place('Camera',camdata,(0,0,0))
S.camera=cam
def frame(target,width,az=14,el=24):
    a,b=math.radians(az),math.radians(el)
    d=Vector((sin(a)*cos(b),-cos(a)*cos(b),sin(b)))
    cam.location=Vector(target)+d*15
    cam.rotation_mode='QUATERNION'
    cam.rotation_quaternion=(-d).to_track_quat('-Z','Y')
    camdata.ortho_scale=width

def render(name,w,h):
    w,h=(w//3,h//3) if draft else (w,h)
    S.render.resolution_x,S.render.resolution_y=w,h
    bpy.ops.render.render()
    bpy.data.images['Render Result'].save_render(str(output/(name+'.png')))

base=collection('Chassis and feed'); conveyor()
left=collection('Pallet 1 • waiting');tray(centres[0],y0,2)
centre=collection('Pallet 2 • open slot');tray(0,y0)
right=collection('Pallet 3 • welding');tray(centres[-1],y0,4)
held=collection('Held candidate'); cell(x0,y0,zheld,True)
station=collection('I • opposed probes');metrology(x0,y0,zheld)
arm=collection('T • robot');robot()
tool=collection('W • welder');weld(centres[2],y0)
locked=collection('Detail • inserted cell');tray(0,y0,1,True)
locked.hide_render=locked.hide_viewport=True
frame((0,-.055,1.651),7.92,16,26)
S.render.resolution_x,S.render.resolution_y=2400,1785
S.render.filepath='//../renders/cell.png'
if not draft:
    bpy.context.preferences.filepaths.save_version=0
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type=='FILE_BROWSER' and space.params:
                    space.params.directory=b'/'*1023
                    space.params.directory=b'//'
    bpy.ops.wm.save_as_mainfile(filepath=str(target/'src'/'fig1_cell.blend'))
if '--scene-only' in sys.argv: sys.exit(0)
render('cell',2400,1785)
def show(*groups):
    for g in (base,left,centre,right,station,arm,tool,held,locked):
        g.hide_render=g not in groups
show(centre,held,station)
frame((-.253,y0,1.284),3.055,24,23)
render('Held',1152,954)
show(locked)
frame((-.253,y0,1.284),3.055,24,23)
render('Installed',1152,954)

# Isolated objects used as station glyphs in the control diagram.
show(held,station)
frame((x0,y0,1.269),2.652,16,22)
render('I',552,492)
show(arm)
frame((-1.505,.388,1.999),4.21,16,22)
render('T',540,540)
show(tool)
frame((centres[-1],.097,1.725),3.47,26,22)
render('W',480,540)
show(left)
frame((centres[0],y0,.942),2.37,18,25)
render('Pallet',690,519)
