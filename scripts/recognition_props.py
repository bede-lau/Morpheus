"""Household objects drawn in code for the recognition benchmark, written as GLB files.

They are original geometry with plain part colours, so no asset licence applies. ``DEVELOPMENT`` kinds may be used for
tuning. ``HELD_OUT``, ``FRESH`` and the SimReady kitchenware in ``SIMREADY`` were held out in turn; since they have
been seen, the third round also tunes on them. ``THIRD`` kinds may not be used for tuning. ``MEASURED`` kinds are the
things of the measured test rooms; they and ``BOX`` were added to the fit for the first release.
Lengths are in metres, z is up and the object rests on z = 0 in a pose it would hold on a table.
"""
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RED,GREEN,BLUE,YELLOW,ORANGE = (200,35,35),(50,140,60),(45,85,170),(240,205,50),(235,130,35)
BROWN,WOOD,WHITE,BLACK,STEEL,PINK,CREAM,PURPLE = (105,65,35),(180,130,80),(238,238,232),(32,32,36),(165,170,178),(240,160,180),(240,222,180),(95,45,115)
SIMREADY = {"mug":"kitchenware_mug_a01","bowl":"kitchenware_bowl_b01","plate":"dishware_plastic_smallPlate_a01","spoon":"kitchenware_spoon_h01"}
# The models of the two measured test rooms, at the size they have there (metres).
MEASURED = {"room mug":("kitchenware_mug_b01",(.074,.1078,.085)),"room cup":("kitchenware_cup_a01",(.0726,.0726,.113)),
            "room book":("morpheus_book",(.12,.165,.0243))}
BOX = (.07,.05,.08)         # the measured tea box, a plain box


def lathe(profile, color, n=20, at=(0,0,0), axis="z", squash=1.):
    """Turn (radius, height) points around an axis."""
    a = np.arange(n)*math.tau/n
    rings = np.array([[(r*math.cos(t),squash*r*math.sin(t),h) for t in a] for r,h in profile])
    faces = []
    for i in range(len(profile)-1):
        for j in range(n):
            p,q,r,s = rings[i,j],rings[i,(j+1)%n],rings[i+1,(j+1)%n],rings[i+1,j]
            faces += [(p,q,r),(p,r,s)]
    return _part(faces,color,at,axis)


def box(size, color, at=(0,0,0), yaw=0., pitch=0.):
    """``at`` is the centre of the box. ``pitch`` turns it about y, then ``yaw`` about z."""
    c = np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])*size
    quads = ((0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3))
    faces = np.array([t for a,b,d,e in quads for t in ((c[a],c[b],c[d]),(c[a],c[d],c[e]))])
    cp,sp,cy,sy = math.cos(pitch),math.sin(pitch),math.cos(yaw),math.sin(yaw)
    turn = np.array(((cy,-sy,0),(sy,cy,0),(0,0,1)))@np.array(((cp,0,sp),(0,1,0),(-sp,0,cp)))
    return faces@turn.T+at,color


def ball(size, color, at=(0,0,0), n=16):
    r = np.linspace(0,math.pi,n//2+2)
    faces,_ = lathe([(math.sin(t),-math.cos(t)) for t in r],color,n)
    return faces*size+at,color


def tube(path, radius, color, n=10):
    """Sweep a circle along points. ``radius`` is one number or one per point."""
    path = np.asarray(path,dtype=float)
    radius = np.broadcast_to(radius,len(path))
    ahead = np.gradient(path,axis=0)
    rings = []
    side = None
    for p,d,r in zip(path,ahead,radius):
        d = d/np.linalg.norm(d)
        side = np.cross(d,(0,0,1) if abs(d[2])<.9 else (1,0,0)) if side is None else side-d*(side@d)
        side = side/np.linalg.norm(side)
        up = np.cross(d,side)
        rings.append([p+r*(math.cos(t)*side+math.sin(t)*up) for t in np.arange(n)*math.tau/n])
    faces = []
    for a,b in zip(rings,rings[1:]):
        for j in range(n):
            faces += [(a[j],b[j],b[(j+1)%n]),(a[j],b[(j+1)%n],a[(j+1)%n])]
    for ring,p,flip in ((rings[0],path[0],1),(rings[-1],path[-1],-1)):
        faces += [(p,ring[j],ring[(j+1)%n])[::flip] for j in range(n)]
    return np.array(faces),color


def slab(outline, height, color, z=0.):
    """Extrude a star-shaped outline of (x, y) points."""
    o = np.asarray(outline,dtype=float)
    m = o.mean(axis=0)
    low,high = np.c_[o,np.full(len(o),z)],np.c_[o,np.full(len(o),z+height)]
    faces = []
    for i in range(len(o)):
        j = (i+1)%len(o)
        faces += [(low[i],low[j],high[j]),(low[i],high[j],high[i]),((*m,z+height),high[i],high[j]),((*m,z),low[j],low[i])]
    return np.array(faces),color


def upright(part, lift=0.):
    """Stand a slab on its edge, so its y axis points up."""
    faces,color = part
    return faces[...,[0,2,1]]*(1,-1,1)+(0,0,lift),color


def _part(faces, color, at, axis):
    faces = np.array(faces,dtype=float)
    if axis=="x":
        faces = faces[...,[2,1,0]]*(1,1,-1)
    if axis=="y":
        faces = faces[...,[0,2,1]]*(1,1,-1)
    return faces+at,color


def arc(radius, start, stop, n, center=(0,0,0), plane="xz"):
    a = np.linspace(start,stop,n)
    flat = np.zeros((n,3))
    flat[:,"xyz".index(plane[0])] = radius*np.cos(a)
    flat[:,"xyz".index(plane[1])] = radius*np.sin(a)
    return flat+center


def circle(r, n=20, center=(0,0)):
    return arc(r,0,math.tau*(n-1)/n,n,(*center,0),"xy")[:,:2]


def star(outer, inner, n=5):
    return [((outer if i%2==0 else inner)*math.cos(math.pi*i/n+math.pi/2),(outer if i%2==0 else inner)*math.sin(math.pi*i/n+math.pi/2)) for i in range(2*n)]


DEVELOPMENT = {
    "banana": lambda: [tube(arc(.055,-.35,2.2,14,(0,0,.016),"xy"),[.004,.010,.014,.016,.016,.016,.016,.016,.016,.015,.013,.010,.005,.004],YELLOW),
                       tube(arc(.055,2.2,2.32,3,(0,0,.016),"xy"),.0045,BROWN)],
    "carrot": lambda: [lathe([(0,0),(.004,.004),(.009,.035),(.014,.07),(.013,.08),(0,.083)],ORANGE,14,(0,0,.014),"x"),
                       *[tube([(.08,0,.014),(.095,y,.018+z),(.108,1.6*y,.016+z)],.003,GREEN,6) for y,z in ((0,.006),(.008,0),(-.008,0))]],
    "pear": lambda: [lathe([(.010,0),(.026,.008),(.033,.026),(.029,.045),(.017,.062),(.012,.074),(0,.080)],(170,190,60),18),
                     tube([(0,0,.078),(.004,0,.095)],.002,BROWN,6)],
    "mushroom": lambda: [lathe([(.012,0),(.010,.02),(.009,.04)],CREAM,16),lathe([(.009,.036),(.036,.036),(.034,.05),(.022,.064),(0,.070)],(190,50,40),20),
                         *[ball((.005,.005,.002),WHITE,(.024*math.cos(a),.024*math.sin(a),.060),8) for a in (.3,1.8,3.2,4.7)]],
    "hammer": lambda: [tube([(-.055,0,.014),(.045,0,.014)],[.008,.007],WOOD,12),box((.020,.055,.022),STEEL,(.052,-.004,.014)),
                       lathe([(0,0),(.013,0),(.013,.012),(0,.012)],STEEL,14,(.052,.020,.014),"y")],
    "screwdriver": lambda: [lathe([(0,0),(.010,.002),(.012,.02),(.010,.04),(.006,.045),(0,.046)],RED,10,(-.055,0,.012),"x"),
                            tube([(-.01,0,.012),(.05,0,.012)],.0032,STEEL,8),box((.012,.008,.002),STEEL,(.053,0,.012))],
    "candle": lambda: [lathe([(0,0),(.024,0),(.024,.070),(.020,.074),(0,.070)],CREAM,20),tube([(0,0,.070),(.002,0,.084)],.0015,BLACK,6),
                       ball((.005,.005,.010),ORANGE,(.002,0,.092),8)],
    "jar": lambda: [lathe([(0,0),(.030,0),(.032,.004),(.032,.058),(.026,.066)],(190,215,215),24),lathe([(.029,.064),(.029,.082),(0,.082)],RED,24)],
    "teapot": lambda: [lathe([(0,0),(.022,0),(.036,.018),(.036,.034),(.022,.052),(0,.055)],BLUE,22),ball((.006,.006,.006),BLUE,(0,0,.060),10),
                       tube([(.030,0,.022),(.046,0,.032),(.056,0,.050)],[.009,.006,.004],BLUE,10),tube(arc(.018,1.7,4.6,9,(-.036,0,.030)),.004,BLUE,8)],
    "vase": lambda: [lathe([(0,0),(.018,0),(.030,.025),(.028,.045),(.012,.070),(.012,.080),(.020,.095),(.017,.095),(.009,.080)],(60,130,150),24)],
    "book": lambda: [box((.075,.100,.003),(140,30,35),(0,0,.0015)),box((.071,.096,.016),WHITE,(.001,0,.011)),box((.075,.100,.003),(140,30,35),(0,0,.0205)),
                     box((.003,.100,.022),(140,30,35),(-.037,0,.011)),box((.040,.012,.001),YELLOW,(0,.02,.0222))],
    "soda can": lambda: [lathe([(.021,0),(.026,.004),(.026,.088),(.021,.094),(0,.093)],RED,24),lathe([(.0262,.036),(.0262,.056)],WHITE,24),box((.012,.006,.001),STEEL,(0,0,.095))],
    "dice": lambda: [box((.044,.044,.044),WHITE,(0,0,.022)),lathe([(.006,0),(0,.0008)],BLACK,12,(0,0,.044)),
                     *[lathe([(.0045,0),(0,.0008)],BLACK,10,(.022,y,z),"x") for y,z in ((-.011,.011),(.011,.033),(0,.022))],
                     *[lathe([(.0045,-.0008),(0,-.0009)],BLACK,10,(-.022,y,z),"x") for y,z in ((-.011,.011),(.011,.033))],
                     *[lathe([(.0045,0),(0,.0008)],BLACK,10,(x,s*.022+(0 if s>0 else -.001),z),"y") for s in (1,-1) for x in (-.011,.011) for z in (.011,.033)]],
    "light bulb": lambda: [lathe([(0,0),(.006,0),(.013,.004),(.013,.022)],STEEL,18,(0,0,.026),"x"),lathe([(.013,.022),(.015,.032),(.026,.055),(.024,.070),(.012,.080),(0,.082)],(250,245,190),20,(0,0,.026),"x")],
    "wine glass": lambda: [lathe([(0,0),(.026,0),(.024,.003),(.004,.006),(.004,.045),(.020,.058),(.026,.075),(.022,.100),(.020,.100),(.023,.075),(0,.052)],(185,205,215),22),
                           lathe([(.0225,.078),(0,.078)],(120,20,45),22)],
    "top hat": lambda: [lathe([(0,0),(.050,0),(.050,.004),(.030,.006),(.030,.016)],BLACK,24),lathe([(.0305,.006),(.0305,.016)],RED,24),lathe([(.030,.016),(.032,.060),(0,.060)],BLACK,24)],
    "rubber duck": lambda: [ball((.036,.026,.022),YELLOW,(0,0,.022)),ball((.018,.017,.017),YELLOW,(.022,0,.054)),ball((.010,.008,.003),ORANGE,(.042,0,.051),10),
                            *[ball((.003,.003,.003),BLACK,(.034,s*.010,.060),8) for s in (1,-1)],tube([(-.026,0,.028),(-.042,0,.044)],[.012,.002],YELLOW,8)],
    "toy train": lambda: [box((.090,.034,.012),BLACK,(0,0,.016)),lathe([(0,0),(.016,0),(.016,.055),(0,.055)],RED,16,(-.010,0,.036),"x"),box((.034,.036,.044),BLUE,(-.028,0,.042)),
                          box((.040,.042,.005),YELLOW,(-.028,0,.066)),lathe([(.005,.050),(.005,.064),(.009,.074),(0,.074)],BLACK,12,(.030,0,0)),
                          *[lathe([(0,0),(.011,0),(.011,.005),(0,.005)],YELLOW,14,(x,y,.011),"y") for x in (-.03,0,.03) for y in (-.022,.017)]],
    "donut": lambda: [_ring(.030,.016,(205,150,85),0),_ring(.030,.0135,PINK,.005),*[box((.006,.002,.002),c,(.030*math.cos(a),.030*math.sin(a),.0345),a*2.3)
                      for a,c in zip(np.arange(10)*.63,(RED,BLUE,WHITE,GREEN,YELLOW)*2)]],
    "wrench": lambda: [box((.075,.014,.008),STEEL,(0,0,.004)),*[slab([(s*x+s*.036,y) for x,y in ((0,-.012),(.012,-.017),(.028,-.014),(.028,-.006),(.012,-.005),(.012,.005),(.028,.006),(.028,.014),(.012,.017),(0,.012))],.009,STEEL) for s in (1,-1)]],
    "frying pan": lambda: [lathe([(0,0),(.036,0),(.042,.014),(.040,.014),(.035,.003),(0,.003)],BLACK,24,(-.020,0,0)),tube([(.020,0,.011),(.075,0,.016)],.005,BROWN,8)],
    "alarm clock": lambda: [lathe([(0,0),(.034,0),(.034,.024),(0,.024)],RED,24,(0,-.012,.042),"y"),lathe([(0,0),(.029,0)],WHITE,24,(0,.0125,.042),"y"),lathe([(0,0),(.029,0)],WHITE,24,(0,-.0125,.042),"y"),
                            *[box((.003,.002,.020),BLACK,(0,s*.0135,.050)) for s in (1,-1)],*[box((.014,.002,.003),BLACK,(.006,s*.0135,.042)) for s in (1,-1)],
                            *[ball((.011,.011,.008),YELLOW,(x,0,.079),10) for x in (-.018,.018)],*[tube([(x*.8,0,.015),(x*1.1,0,0)],.004,BLACK,8) for x in (-.026,.026)]],
}


def _ring(radius, thick, color, lift):
    n = 24
    path = arc(radius,0,math.tau,n+1,(0,0,thick+lift),"xy")
    return tube(path,thick,color,12)


HELD_OUT = {
    "strawberry": lambda: [lathe([(0,0),(.012,.006),(.028,.038),(.027,.052),(.014,.060),(0,.061)],(215,30,45),16,(0,0,0)),
                           *[tube([(0,0,.060),(.016*math.cos(a),.016*math.sin(a),.063),(.026*math.cos(a),.026*math.sin(a),.056)],[.004,.004,.001],GREEN,6) for a in np.arange(6)*math.tau/6],
                           tube([(0,0,.06),(.003,0,.074)],.002,GREEN,6),*[ball((.002,.002,.002),YELLOW,(r*math.cos(a+k),r*math.sin(a+k),z),6) for k,(r,z) in enumerate(((.019,.022),(.025,.032),(.0285,.043))) for a in np.arange(7)*math.tau/7]],
    "pineapple": lambda: [lathe([(0,0),(.020,.001),(.028,.018),(.028,.038),(.018,.056),(0,.058)],(215,155,45),12),
                          *[tube([(0,0,.054),(r*.5*math.cos(a),r*.5*math.sin(a),.075),(r*math.cos(a),r*math.sin(a),h)],[.006,.005,.001],GREEN,6) for r,h,k in ((.024,.090,0),(.012,.104,.4)) for a in np.arange(7)*math.tau/7+k]],
    "eggplant": lambda: [lathe([(0,0),(.016,.004),(.023,.022),(.020,.048),(.013,.072),(.009,.082)],PURPLE,18,(-.045,0,.023),"x"),lathe([(.0145,.070),(.011,.084),(.004,.088),(.003,.100),(0,.100)],GREEN,10,(-.045,0,.023),"x")],
    "corn": lambda: [lathe([(0,0),(.008,.002),(.014,.020),(.016,.050),(.013,.080),(.004,.098),(0,.100)],YELLOW,14,(-.040,0,.017),"x"),
                     *[tube([(-.048,0,.016),(-.02,y,.014),(.016,y*1.4,.012)],[.006,.010,.002],GREEN,8) for y in (-.012,.012)]],
    "cupcake": lambda: [lathe([(0,0),(.020,0),(.029,.032)],BLUE,16),lathe([(.032,.030),(.034,.038),(.024,.046),(.026,.050),(.015,.058),(.016,.062),(0,.072)],PINK,18),ball((.007,.007,.007),RED,(0,0,.074),10)],
    "ice cream cone": lambda: [lathe([(0,0),(.022,.060)],(210,150,80),14,(-.052,0,.026),"x"),ball((.026,.026,.026),PINK,(.018,0,.026)),ball((.018,.021,.021),CREAM,(.038,0,.026))],
    "bowling pin": lambda: [lathe([(0,0),(.012,0),(.020,.020),(.021,.034),(.013,.058),(.009,.070),(.012,.086),(.009,.098),(0,.102)],WHITE,18),lathe([(.0105,.068),(.0095,.072)],RED,18),lathe([(.0110,.062),(.0100,.066)],RED,18)],
    "dumbbell": lambda: [tube([(-.045,0,.022),(.045,0,.022)],.006,STEEL,10),*[lathe([(0,0),(.022,0),(.022,.018),(0,.018)],BLACK,8,(x,0,.022),"x") for x in (-.048,.030)]],
    "trophy": lambda: [box((.036,.036,.016),BROWN,(0,0,.008)),lathe([(.014,.016),(.005,.022),(.005,.040),(.018,.050),(.026,.070),(.028,.092),(.024,.092),(.020,.070),(0,.056)],(225,180,50),20),
                       *[tube(arc(.013,-math.pi/2,math.pi/2,8,(.024,0,.074))*(s,1,1),.003,(225,180,50),8) for s in (1,-1)]],
    "flashlight": lambda: [lathe([(0,0),(.012,0),(.012,.066),(.021,.080),(.021,.096)],BLACK,16,(-.050,0,.021),"x"),lathe([(0,.094),(.019,.095)],(255,250,190),16,(-.050,0,.021),"x"),box((.012,.008,.005),RED,(-.005,0,.034))],
    "paintbrush": lambda: [tube([(-.055,0,.008),(-.030,0,.009),(.005,0,.008)],[.004,.007,.006],WOOD,10),box((.018,.026,.012),STEEL,(.014,0,.008)),box((.030,.025,.010),(70,50,40),(.037,0,.008))],
    "snowman": lambda: [ball((.026,.026,.022),WHITE,(0,0,.020)),ball((.018,.018,.017),WHITE,(0,0,.052)),ball((.013,.013,.013),WHITE,(0,0,.077)),
                        lathe([(.017,.086),(.017,.088),(.011,.089),(.011,.102),(0,.102)],BLACK,16),tube([(.012,0,.077),(.026,0,.076)],[.0035,.0008],ORANGE,8),
                        *[ball((.002,.002,.002),BLACK,(.012,y,.081),6) for y in (-.004,.004)],*[ball((.0025,.0025,.0025),BLACK,(x,0,z),6) for x,z in ((.017,.057),(.018,.049))]],
    "sailboat": lambda: [slab([(-.040,-.010),(-.025,-.018),(.020,-.018),(.048,0),(.020,.018),(-.025,.018),(-.040,.010)],.018,(150,40,40)),tube([(0,0,.018),(0,0,.105)],.002,WOOD,8),
                         upright(slab([(.004,.026),(.040,.026),(.004,.102)],.002,WHITE)),upright(slab([(-.004,.026),(-.030,.026),(-.004,.086)],.002,WHITE))],
    "toy airplane": lambda: [tube([(-.05,0,.018),(-.03,0,.016),(.030,0,.016),(.045,0,.015),(.052,0,.014)],[.004,.009,.011,.009,.002],WHITE,14),
                             slab([(-.012,-.050),(.004,-.050),(.020,0),(.004,.050),(-.012,.050),(-.004,0)],.003,BLUE,.012),slab([(-.050,-.020),(-.042,-.020),(-.034,0),(-.042,.020),(-.050,.020)],.003,BLUE,.018),
                             upright(slab([(-.050,.020),(-.036,.020),(-.048,.042),(-.054,.042)],.003,RED))],
    "rocket": lambda: [lathe([(0,.010),(.014,.010),(.018,.035),(.017,.062),(.010,.085),(0,.105)],WHITE,18),lathe([(.0125,.080),(.0100,.0865),(0,.107)],RED,18),
                       *[box((.018,.003,.028),RED,(.021*math.cos(a),.021*math.sin(a),.014),a) for a in np.arange(3)*math.tau/3],lathe([(0,0),(.007,0)],BLUE,14,(.0175,0,.058),"x"),lathe([(0,0),(.007,0)],BLUE,14,(-.0175,0,.058),"x")],
    "cactus": lambda: [lathe([(0,0),(.018,0),(.024,.028),(.020,.028),(0,.026)],(190,95,55),18),tube([(0,0,.024),(0,0,.080),(0,0,.092),(0,0,.097)],[.012,.012,.008,.001],GREEN,10),
                       tube([(0,.010,.048),(0,.026,.050),(0,.029,.060),(0,.029,.076)],[.006,.007,.007,.003],GREEN,8),tube([(0,-.010,.040),(0,-.026,.042),(0,-.029,.050),(0,-.029,.064)],[.006,.007,.007,.003],GREEN,8)],
    "traffic cone": lambda: [box((.062,.062,.006),ORANGE,(0,0,.003)),lathe([(.024,.006),(.016,.040)],ORANGE,18),lathe([(.016,.040),(.0115,.060)],WHITE,18),lathe([(.0115,.060),(.005,.088),(0,.088)],ORANGE,18)],
    "padlock": lambda: [box((.050,.044,.020),(215,170,60),(0,-.014,.010)),tube([(-.016,.008,.010),*arc(.016,math.pi,0,9,(0,.030,.010),"xy"),(.016,.008,.010)],.0045,STEEL,10),lathe([(.005,0),(0,.001)],BLACK,12,(0,-.014,.020)),box((.003,.010,.001),BLACK,(0,-.020,.0203))],
    "guitar": lambda: [slab([*circle(.022,14,(-.034,0))[4:11],*circle(.016,14,(-.008,0))[-3:],*circle(.016,14,(-.008,0))[:4]],.014,(190,105,45)),lathe([(.007,0),(0,.0006)],BLACK,14,(-.014,0,.014)),
                       box((.056,.007,.004),BROWN,(.030,0,.015)),box((.014,.012,.004),BLACK,(.062,0,.015)),box((.004,.016,.003),BLACK,(-.036,0,.0155))],
    "bell": lambda: [lathe([(.034,0),(.032,.006),(.022,.020),(.020,.042),(.012,.054),(0,.057)],(225,180,50),22),tube([(0,0,.055),(0,0,.072),(0,0,.094)],[.004,.007,.008],BROWN,12)],
}

# Drawn for the second held-out run. HELD_OUT above was scored in the first one and is now only a regression check.
FRESH = {
    "pumpkin": lambda: [*[ball((.017,.022,.025),ORANGE,(.017*math.cos(a),.017*math.sin(a),.025),12) for a in np.arange(8)*math.tau/8],
                        tube([(0,0,.045),(.003,0,.056),(.010,0,.062)],[.005,.004,.004],GREEN,8)],
    "crown": lambda: [lathe([(.032,0),(.034,.030),(.031,.030),(.029,0)],YELLOW,24),*[(upright(slab([(-.009,.028),(.009,.028),(0,.056)],.003,YELLOW))[0]@np.array(((math.sin(a),-math.cos(a),0),(math.cos(a),math.sin(a),0),(0,0,1)))
                                     +(.031*math.cos(a),.031*math.sin(a),0),YELLOW) for a in np.arange(8)*math.tau/8],
                      *[ball((.004,.004,.004),RED,(.033*math.cos(a),.033*math.sin(a),.015),8) for a in np.arange(8)*math.tau/8]],
    "boot": lambda: [box((.078,.030,.008),BLACK,(.008,0,.004)),ball((.026,.016,.017),BROWN,(.022,0,.018),14),tube([(-.012,0,.008),(-.014,0,.040),(-.015,0,.085)],[.019,.017,.020],BROWN,16),
                     *[tube([(.004+.006*i,-.007,.028+.012*(2-i)),(.004+.006*i,.007,.028+.012*(2-i))],.0018,CREAM,6) for i in range(3)]],
    "turtle": lambda: [ball((.036,.030,.026),(70,95,45),(0,0,.018),14),ball((.013,.010,.010),GREEN,(.043,0,.020),12),
                       *[ball((.012,.007,.006),GREEN,(x,y,.006),10) for x in (-.024,.024) for y in (-.026,.026)],tube([(-.034,0,.010),(-.048,0,.007)],[.004,.001],GREEN,6)],
    "snail": lambda: [tube([(-.045,0,.004),(-.015,0,.008),(.020,0,.008),(.036,0,.014),(.044,0,.030)],[.002,.009,.010,.009,.008],CREAM,12),
                      *[lathe([(0,-.013+.002*i),(r,-.010+.002*i),(r,.010-.002*i),(0,.013-.002*i)],c,20,(x,0,z),"y") for i,(r,c,x,z) in enumerate(((.027,BROWN,-.006,.038),))],
                      *[tube(arc(r,0,math.tau,18,(-.006,y,.038),"xz"),.0022,CREAM,6) for r in (.010,.019) for y in (-.0135,.0135)],
                      *[tube([(.045,y,.034),(.052,1.8*y,.050)],[.0018,.0024],CREAM,6) for y in (-.004,.004)]],
    "teddy bear": lambda: [ball((.022,.024,.026),BROWN,(0,0,.026)),ball((.019,.021,.019),BROWN,(.003,0,.062)),ball((.008,.009,.007),CREAM,(.020,0,.058),10),
                           *[ball((.006,.009,.009),BROWN,(.001,s*.018,.078),10) for s in (1,-1)],*[ball((.018,.010,.010),BROWN,(.022,s*.018,.010),10) for s in (1,-1)],
                           *[ball((.010,.008,.017),BROWN,(.010,s*.026,.038),10) for s in (1,-1)],*[ball((.0025,.0025,.0025),BLACK,(.020,s*.008,.067),6) for s in (1,-1)],
                           ball((.003,.004,.003),BLACK,(.027,0,.060),6)],
    "robot": lambda: [box((.026,.036,.036),STEEL,(0,0,.038)),box((.024,.026,.022),STEEL,(0,0,.070)),*[box((.014,.012,.020),BLUE,(0,s*.010,.010)) for s in (1,-1)],
                      *[tube([(0,s*.022,.050),(.004,s*.027,.034),(.014,s*.027,.028)],.0045,BLUE,8) for s in (1,-1)],*[lathe([(.004,0),(0,.001)],YELLOW,10,(.0122,s*.006,.072),"x") for s in (1,-1)],
                      tube([(0,0,.081),(0,0,.092)],.0015,BLACK,6),ball((.004,.004,.004),RED,(0,0,.094),8),box((.001,.020,.012),BLACK,(.0135,0,.042))],
    "toy house": lambda: [box((.056,.046,.040),CREAM,(0,0,.020)),(upright(slab([(-.032,.040),(.032,.040),(0,.068)],.054,RED))[0]+(0,.027,0),RED),box((.002,.012,.022),BROWN,(.0285,0,.011)),*[box((.002,.009,.009),BLUE,(.0285,s*.015,.026)) for s in (1,-1)],
                          box((.009,.009,.022),BROWN,(-.014,.010,.062))],
    "octopus": lambda: [ball((.023,.023,.027),PINK,(0,0,.045)),*[tube([(.010*math.cos(a),.010*math.sin(a),.028),(.026*math.cos(a),.026*math.sin(a),.012),(.040*math.cos(a+.15),.040*math.sin(a+.15),.005),
                        (.050*math.cos(a+.4),.050*math.sin(a+.4),.008)],[.008,.007,.005,.002],PINK,8) for a in np.arange(8)*math.tau/8],*[ball((.004,.005,.005),WHITE,(.021,s*.008,.050),8) for s in (1,-1)],
                        *[ball((.002,.003,.003),BLACK,(.0245,s*.008,.050),6) for s in (1,-1)]],
    "crab": lambda: [ball((.024,.032,.013),RED,(0,0,.018),14),*[tube([(x,s*.026,.018),(1.3*x,s*.042,.022),(1.5*x,s*.052,.003)],[.0035,.003,.001],RED,6) for s in (1,-1) for x in (-.016,-.005,.006)],
                     *[tube([(.014,s*.024,.018),(.030,s*.034,.018)],.004,RED,8) for s in (1,-1)],*[ball((.013,.006,.007),RED,(.045,s*(.031+d),.018),10) for s in (1,-1) for d in (-.006,.006)],
                     *[tube([(.018,s*.007,.026),(.022,s*.008,.036)],[.0015,.003],BLACK,6) for s in (1,-1)]],
    "bone": lambda: [tube([(-.036,0,.011),(0,0,.010),(.036,0,.011)],[.009,.007,.009],CREAM,12),*[ball((.012,.011,.011),CREAM,(sx*.043,sy*.010,.011),12) for sx in (1,-1) for sy in (1,-1)]],
    "key": lambda: [tube(arc(.016,0,math.tau,20,(-.032,0,.005),"xy"),.0045,YELLOW,8),tube([(-.017,0,.005),(.050,0,.005)],.004,YELLOW,8),
                    *[box((.006,.016,.006),YELLOW,(x,.009,.005)) for x in (.032,.045)]],
    "scissors": lambda: [*[slab([(-.004,-s*.006),(.008,-s*.007),(.056,s*.004),(.004,s*.004)],.004,STEEL,.004+.003*(s>0)) for s in (1,-1)],*[tube([(0,s*.003,.006),(-.022,s*.012,.006)],.004,BLUE,8) for s in (1,-1)],
                         *[tube(arc(.013,0,math.tau,18,(-.036,s*.017,.006),"xy"),.004,BLUE,8) for s in (1,-1)]],
    "axe": lambda: [tube([(-.055,0,.010),(0,.002,.010),(.045,0,.010)],[.007,.006,.007],WOOD,10),slab([(.024,-.008),(.044,-.008),(.050,.030),(.038,.036),(.026,.034),(.016,.026)],.010,STEEL,.005)],
    "saw": lambda: [slab([(-.020,-.016),(.060,-.004),(.060,.008),*[(.060-.008*i-.004*(i%1),.008+.003*(i%2)) for i in range(1,10)],(-.020,.014)],.004,STEEL,.006),
                    tube([(-.022,.012,.009),(-.046,.014,.009),(-.050,-.006,.009),(-.040,-.018,.009),(-.020,-.012,.009)],.007,WOOD,10)],
    "croissant": lambda: [tube(arc(.032,-.25,math.pi+.25,19,(0,-.010,.017),"xy"),[.004+.013*math.sin(math.pi*i/18)-.003*(i%3==0) for i in range(19)],(205,140,65),12)],
    "pretzel": lambda: [tube([(.034*math.sin(t)*(1+.15*math.cos(2*t)),.030*math.cos(t),.009) for t in np.linspace(.35,math.tau-.35,22)],.007,(150,85,40),10),
                        tube([(.012,.027,.009),(.004,.008,.013),(-.018,-.022,.013)],.006,(150,85,40),10),tube([(-.012,.027,.009),(-.004,.008,.021),(.018,-.022,.013)],.006,(150,85,40),10)],
    "grapes": lambda: [*[ball((.010,.010,.010),PURPLE,(x,y,z),10) for x,y,z in ((-.034,0,.010),(-.020,-.009,.010),(-.020,.009,.010),(-.004,-.017,.010),(-.004,0,.010),(-.004,.017,.010),(.012,-.010,.010),(.012,.010,.010),
                        (-.014,0,.024),(.002,-.009,.024),(.002,.009,.024),(.014,0,.022))],tube([(.016,0,.018),(.030,0,.020),(.042,.004,.022)],.0025,BROWN,6)],
    "anchor": lambda: [tube([(-.040,0,.007),(.036,0,.007)],.0055,BLUE,10),tube(arc(.034,math.pi-1.25,math.pi+1.25,13,(-.008,0,.007),"xy"),.0055,BLUE,10),tube([(.022,-.018,.007),(.022,.018,.007)],.0045,BLUE,8),
                       tube(arc(.008,0,math.tau,14,(.044,0,.007),"xy"),.0035,BLUE,8),*[slab([(-.026,s*.042),(-.002,s*.037),(-.022,s*.020)],.008,BLUE,.003) for s in (1,-1)]],
    "candy cane": lambda: [tube(np.r_[[(x,0,.0076) for x in np.linspace(-.055,.020,9)],arc(.018,-math.pi/2+.2,math.pi*.6,10,(.020,.018,.0076),"xy")][i:i+2],.0075,RED if i%2 else WHITE,10) for i in range(18)],
    "windmill": lambda: [lathe([(0,0),(.024,0),(.015,.060),(0,.060)],CREAM,8),lathe([(.017,.060),(0,.078)],RED,8),box((.002,.010,.018),BROWN,(.0225,0,.010)),
                         *[(upright(slab([(-.004,.006),(.006,.006),(.006,.040),(-.004,.040)],.002,WOOD))[0]@np.array(((0,1,0),(-1,0,0),(0,0,1)))@np.array(((1,0,0),(0,math.cos(a),math.sin(a)),(0,-math.sin(a),math.cos(a))))
                            +(.024,0,.062),WOOD) for a in np.arange(4)*math.pi/2+.6],tube([(.010,0,.062),(.027,0,.062)],.003,BLACK,8)],
    "fire hydrant": lambda: [lathe([(0,0),(.024,0),(.024,.006),(.016,.008),(.016,.054),(.020,.055),(.020,.060),(.015,.070),(.006,.077),(.006,.084),(0,.084)],RED,18),
                             *[lathe([(0,0),(.008,0),(.008,.012),(.010,.012),(.010,.017),(0,.017)],YELLOW,12,(0,s*.014,.040),"y") if s>0 else (lathe([(0,0),(.008,0),(.008,.012),(.010,.012),(.010,.017),(0,.017)],YELLOW,12,(0,0,0),"y")[0]*(1,-1,1)+(0,-.014,.040),YELLOW) for s in (1,-1)],
                             lathe([(0,0),(.010,0),(.010,.010),(.012,.010),(.012,.015),(0,.015)],YELLOW,12,(.013,0,.036),"x")],
    "chess pawn": lambda: [lathe([(0,0),(.024,0),(.024,.007),(.018,.012),(.011,.022),(.008,.046),(.015,.050),(.015,.053),(.008,.056)],BLACK,22),ball((.014,.014,.014),BLACK,(0,0,.068))],
    "lollipop": lambda: [lathe([(0,-.006),(.018,-.005),(.024,0),(.018,.005),(0,.006)],PINK,22,(.030,0,.008)),tube([(.008,0,.007),(-.060,0,.004)],.003,WHITE,8),
                         *[tube(arc(r,0,math.tau,18,(.030,0,.0138-.0035*(r>.012)),"xy"),.0014,WHITE,6) for r in (.007,.014)]],
}

# The third held-out set. Kinds and their lookalikes were chosen, and these shapes drawn, without looking at which names
# the selector's list contains, and before any recognition model saw them.
THIRD = {
    "burger": lambda: [lathe([(0,0),(.030,0),(.032,.012),(0,.012)],(205,140,70),22),lathe([(.0345,.012),(.0345,.016)],GREEN,14),lathe([(0,.016),(.033,.016),(.033,.026),(0,.026)],BROWN,20),
                       box((.058,.058,.002),YELLOW,(0,0,.027),.4),lathe([(0,.028),(.032,.028),(.031,.038),(.022,.049),(0,.054)],(205,140,70),22),
                       *[ball((.0025,.0015,.001),CREAM,(.017*math.cos(a),.017*math.sin(a),.0515),6) for a in np.arange(6)*math.tau/6]],
    "pizza slice": lambda: [slab([(-.050,0),(.038,-.030),(.038,.030)],.008,YELLOW),tube([(.040,-.031,.009),(.043,0,.009),(.040,.031,.009)],.009,(205,140,70),10),
                            *[lathe([(.008,0),(.008,.002),(0,.002)],RED,12,(x,y,.008)) for x,y in ((-.015,0),(.012,.011),(.018,-.013))]],
    "chili pepper": lambda: [tube([(-.042,0,.012),(-.020,0,.013),(.010,.004,.012),(.034,.014,.009),(.052,.028,.006)],[.010,.012,.010,.006,.001],RED,14),
                             tube([(-.040,0,.012),(-.050,0,.013),(-.064,-.006,.018)],[.010,.004,.003],GREEN,10)],
    "acorn": lambda: [lathe([(0,0),(.003,.004),(.018,.018),(.022,.036),(.021,.046)],(190,130,60),18,(-.030,0,.025),"x"),lathe([(.025,.042),(.025,.052),(.016,.064),(0,.068)],BROWN,18,(-.030,0,.025),"x"),
                      tube([(.036,0,.025),(.050,0,.028)],.003,BROWN,8)],
    "hourglass": lambda: [*[lathe([(0,z),(.028,z),(.028,z+.006),(0,z+.006)],WOOD,20) for z in (0,.090)],lathe([(.022,.006),(.022,.026),(.004,.048),(.022,.070),(.022,.090)],(190,215,220),20),
                          lathe([(.0225,.007),(.0225,.020),(0,.030)],(225,190,110),18),*[tube([(.026*math.cos(a),.026*math.sin(a),.004),(.026*math.cos(a),.026*math.sin(a),.092)],.0025,WOOD,8) for a in np.arange(3)*math.tau/3]],
    "watering can": lambda: [lathe([(0,0),(.026,0),(.024,.044),(.018,.046)],GREEN,20),tube([(.022,0,.012),(.040,0,.030),(.056,0,.054)],[.007,.005,.004],GREEN,10),
                             lathe([(.004,0),(.012,.010),(0,.011)],GREEN,14,(.054,0,.050)),tube(arc(.022,.6,3.9,12,(-.016,0,.042)),.0035,GREEN,8)],
    "birdhouse": lambda: [box((.042,.042,.048),WOOD,(0,0,.030)),*[box((.036,.056,.004),RED,(s*.013,0,.066),0.,s*.75) for s in (1,-1)],lathe([(.009,0),(0,.0008)],BLACK,16,(.0212,0,.038),"x"),
                          tube([(.020,0,.020),(.034,0,.020)],.0025,BROWN,8),box((.056,.050,.006),BROWN,(0,0,.003)),(upright(slab([(-.021,.054),(.021,.054),(0,.074)],.040,WOOD))[0]+(0,.020,0),WOOD)],
    "toy tractor": lambda: [box((.050,.022,.020),RED,(.014,0,.030)),box((.028,.030,.034),RED,(-.020,0,.050)),box((.030,.034,.004),BLACK,(-.020,0,.068)),*[lathe([(0,-.005),(.023,-.005),(.023,.005),(0,.005)],BLACK,20,(-.022,s*.022,.023),"y") for s in (1,-1)],
                            *[lathe([(0,-.0058),(.011,-.0058),(.011,.0058),(0,.0058)],YELLOW,16,(-.022,s*.022,.023),"y") for s in (1,-1)],*[lathe([(0,-.004),(.012,-.004),(.012,.004),(0,.004)],BLACK,16,(.030,s*.017,.012),"y") for s in (1,-1)],
                            tube([(.026,0,.038),(.026,0,.062)],.003,BLACK,8)],
    "toy helicopter": lambda: [ball((.026,.018,.018),BLUE,(.010,0,.028)),tube([(-.008,0,.032),(-.055,0,.036)],[.009,.003],BLUE,10),box((.010,.003,.020),BLUE,(-.056,0,.044)),tube([(.008,0,.044),(.008,0,.053)],.003,BLACK,8),
                               *[box((.092,.008,.002),BLACK,(.008,0,.054),a) for a in (.5,.5+math.pi/2)],*[tube([(-.014,s*.015,.003),(.032,s*.015,.003),(.038,s*.015,.007)],.0025,BLACK,8) for s in (1,-1)],
                               *[tube([(x,s*.015,.003),(x,s*.010,.018)],.002,BLACK,6) for x in (0,.020) for s in (1,-1)],ball((.013,.0150,.012),(190,215,220),(.025,0,.031),12)],
    "school bus": lambda: [box((.092,.034,.034),YELLOW,(-.004,0,.028)),box((.016,.030,.018),YELLOW,(.048,0,.020)),*[box((.012,.036,.010),BLACK,(x,0,.036)) for x in (-.040,-.023,-.006,.011,.028)],box((.094,.0355,.002),BLACK,(-.004,0,.020)),
                           *[lathe([(0,-.004),(.010,-.004),(.010,.004),(0,.004)],BLACK,16,(x,s*.016,.010),"y") for x in (-.030,.034) for s in (1,-1)]],
    "penguin": lambda: [ball((.022,.024,.034),BLACK,(0,0,.034)),ball((.014,.018,.026),WHITE,(.011,0,.031)),ball((.016,.016,.016),BLACK,(.002,0,.074)),tube([(.015,0,.073),(.030,0,.071)],[.005,.001],ORANGE,8),
                        *[ball((.004,.004,.004),WHITE,(.015,s*.007,.079),8) for s in (1,-1)],*[ball((.006,.005,.022),BLACK,(0,s*.025,.036),10) for s in (1,-1)],*[ball((.013,.008,.004),ORANGE,(.014,s*.010,.004),10) for s in (1,-1)]],
    "elephant": lambda: [ball((.034,.024,.024),(140,145,155),(-.010,0,.040)),ball((.019,.018,.019),(140,145,155),(.030,0,.052)),*[tube([(x,s*.012,0),(x,s*.012,.034)],.0085,(140,145,155),10) for x in (-.028,.010) for s in (1,-1)],
                         *[ball((.004,.016,.018),(160,150,160),(.022,s*.026,.054),12) for s in (1,-1)],tube([(.046,0,.050),(.056,0,.034),(.057,0,.016),(.064,0,.010)],[.008,.006,.005,.003],(140,145,155),10),
                         *[tube([(.044,s*.008,.042),(.056,s*.010,.036)],[.0025,.001],WHITE,6) for s in (1,-1)],tube([(-.043,0,.046),(-.050,0,.028)],.002,(140,145,155),6)],
    "whale": lambda: [ball((.042,.024,.022),BLUE,(.008,0,.022)),tube([(-.022,0,.022),(-.042,0,.028),(-.054,0,.038)],[.015,.008,.004],BLUE,12),*[ball((.008,.014,.004),BLUE,(-.057,s*.012,.041),10) for s in (1,-1)],
                      ball((.034,.019,.012),WHITE,(.013,0,.0125)),*[ball((.0025,.0025,.0025),BLACK,(.036,s*.0165,.026),6) for s in (1,-1)],*[ball((.012,.010,.003),BLUE,(.008,s*.026,.012),10) for s in (1,-1)]],
    "butterfly": lambda: [tube([(-.024,0,.008),(0,0,.008),(.024,0,.009)],[.002,.004,.004],BLACK,8),*[slab([(.002,s*.002),(.024,s*.014),(.034,s*.036),(.020,s*.046),(.004,s*.034)][::s],.003,ORANGE,.007) for s in (1,-1)],
                          *[slab([(0,s*.002),(-.002,s*.030),(-.018,s*.036),(-.028,s*.022),(-.014,s*.006)][::s],.003,ORANGE,.006) for s in (1,-1)],*[tube([(.024,s*.001,.010),(.040,s*.010,.013)],.001,BLACK,6) for s in (1,-1)],
                          *[lathe([(.006,0),(0,.0006)],BLACK,12,(x,s*y,.0100)) for x,y in ((.020,.034),) for s in (1,-1)],*[box((.030,.020,.006),ORANGE,(0,0,.003)) for _ in (0,)]],
    "ladybug": lambda: [(lathe([(0,.002),(.029,.002),(.029,.006),*[(.029*math.cos(t),.006+.026*math.sin(t)) for t in np.linspace(.2,math.pi/2,7)]],RED,20)[0]*(1.1,.9,1)+(-.004,0,0),RED),ball((.012,.014,.012),BLACK,(.028,0,.010),12),tube([(x,0,.006+.0262*math.sqrt(max(0,1-((x+.004)/.032)**2))) for x in np.linspace(-.033,.024,10)],.0012,BLACK,6),
                        *[ball((.006,.006,.003),BLACK,(x,s*.012,.006+.026*math.sqrt(1-((x+.004)/.032)**2-(.012/.026)**2)),10) for x in (-.018,0,.013) for s in (1,-1)],*[tube([(x,s*.020,.006),(1.1*x,s*.034,.002)],.002,BLACK,6) for x in (-.018,-.002,.014) for s in (1,-1)]],
    "spinning top": lambda: [lathe([(0,0),(.004,.006),(.030,.030),(.032,.036)],RED,24),lathe([(.032,.036),(.026,.046)],YELLOW,24),lathe([(.026,.046),(.008,.054),(0,.054)],BLUE,24),tube([(0,0,.052),(0,0,.078)],.004,WOOD,10),ball((.006,.006,.006),WOOD,(0,0,.080),10)],
    "treasure chest": lambda: [box((.050,.074,.030),BROWN,(0,0,.015)),(lathe([(0,0),(.025,0),(.025,.074),(0,.074)],BROWN,24,(0,-.037,.030),"y")),*[lathe([(.0262,0),(.0262,.007)],YELLOW,24,(0,y,.030),"y") for y in (-.032,.025)],
                               *[box((.052,.007,.030),YELLOW,(0,y,.015)) for y in (-.0285,.0285)],box((.004,.014,.014),YELLOW,(.026,0,.028)),box((.052,.076,.002),BLACK,(0,0,.030))],
    "microphone": lambda: [lathe([(0,0),(.009,0),(.013,.068),(.016,.070),(.016,.074)],BLACK,18,(-.052,0,.020),"x"),ball((.022,.020,.020),STEEL,(.036,0,.020)),lathe([(.0205,-.002),(.0205,.002)],BLACK,20,(.034,0,.020),"x"),box((.012,.005,.003),RED,(-.006,0,.0325))],
    "binoculars": lambda: [*[lathe([(0,0),(.016,0),(.018,.006),(.017,.036),(.011,.050),(.011,.066),(.013,.068),(.013,.076),(0,.076)],BLACK,18,(-.038,s*.020,.019),"x") for s in (1,-1)],
                           box((.030,.024,.008),STEEL,(0,0,.020)),lathe([(0,0),(.007,0),(.007,.016),(0,.016)],STEEL,14,(.004,0,.028),"x"),*[lathe([(.014,0),(0,.0005)],BLUE,16,(-.0386,s*.020,.019),"x") for s in (1,-1)]],
    "megaphone": lambda: [lathe([(.034,0),(.026,.012),(.011,.056),(.011,.074),(.015,.080),(0,.080)],WHITE,22,(-.044,0,.034),"x"),lathe([(.0345,0),(.032,.005)],RED,22,(-.044,0,.034),"x"),tube([(.014,0,.024),(.010,0,.002)],[.007,.006],RED,10),lathe([(.030,.008),(0,.030)],BLACK,20,(-.046,0,.034),"x")],
    "rolling pin": lambda: [lathe([(0,0),(.016,0),(.016,.066),(0,.066)],WOOD,20,(-.033,0,.016),"x"),*[lathe([(.004,0),(.004,.004),(.007,.010),(.007,.020),(0,.024)],RED,14,(.033,0,.016),"x") for _ in (0,)],
                            (lathe([(.004,0),(.004,.004),(.007,.010),(.007,.020),(0,.024)],RED,14,(0,0,0),"x")[0]*(-1,-1,1)+(-.033,0,.016),RED)],
    "plunger": lambda: [lathe([(.030,0),(.030,.006),(.026,.020),(.012,.032),(.008,.036),(0,.036)],(170,50,40),22),tube([(0,0,.034),(0,0,.108)],.0045,WOOD,12)],
    "lighthouse": lambda: [lathe([(0,0),(.030,0),(.028,.008),(0,.008)],STEEL,18),*[lathe([(.020-.0018*i,.008+.014*i),(.0182-.0018*i,.022+.014*i)],(RED,WHITE)[i%2],20) for i in range(5)],lathe([(0,.078),(.016,.078),(.016,.081),(0,.081)],BLACK,18),
                           lathe([(.008,.081),(.008,.094)],YELLOW,14),lathe([(.012,.094),(0,.106)],RED,18)],
    "horseshoe": lambda: [tube([(-.024,-.036,.006),*arc(.028,math.pi*1.12,-math.pi*.12,16,(0,.006,.006),"xy"),(.024,-.036,.006)],.0068,STEEL,10),*[ball((.002,.002,.001),BLACK,(.028*math.cos(a),.006+.028*math.sin(a),.0125),6) for a in (.2,.8,1.57,2.3,2.9)]],
}


def write(parts, path):
    """One mesh with one primitive and one flat material per part."""
    doc = dict(asset=dict(version="2.0"),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0)],meshes=[dict(primitives=[])],
               materials=[],accessors=[],bufferViews=[])
    blob = b""
    for faces,color in parts:
        a,b = faces[:,1]-faces[:,0],faces[:,2]-faces[:,0]
        faces = faces[np.linalg.norm(np.cross(a,b),axis=1)>1e-9]
        points,index = np.unique(np.round(faces.reshape(-1,3)[:,[0,2,1]]*(1,1,-1),7),axis=0,return_inverse=True)
        data,order = points.astype("<f4").tobytes(),index.astype("<u4").tobytes()
        at = len(doc["accessors"])
        doc["meshes"][0]["primitives"].append(dict(attributes=dict(POSITION=at),indices=at+1,material=len(doc["materials"])))
        doc["materials"].append(dict(pbrMetallicRoughness=dict(baseColorFactor=[*(round(v/255,4) for v in color),1.])))
        doc["accessors"].append(dict(bufferView=len(doc["bufferViews"]),componentType=5126,count=len(points),type="VEC3",
                                     min=points.min(axis=0).tolist(),max=points.max(axis=0).tolist()))
        doc["accessors"].append(dict(bufferView=at+1,componentType=5125,count=len(index),type="SCALAR"))
        doc["bufferViews"] += [dict(buffer=0,byteOffset=len(blob),byteLength=len(data)),
                               dict(buffer=0,byteOffset=len(blob)+len(data),byteLength=len(order))]
        blob += data+order
    doc["buffers"] = [dict(byteLength=len(blob))]
    text = json.dumps(doc,separators=(",",":")).encode()
    text += b" "*(-len(text)%4)
    Path(path).write_bytes(struct.pack("<4sII",b"glTF",2,28+len(text)+len(blob))+struct.pack("<I4s",len(text),b"JSON")+text
                           +struct.pack("<I4s",len(blob),b"BIN\0")+blob)


def simready(kind):
    """A committed SimReady mesh with its texture baked to 27 flat colours, because the prop loader caps the size."""
    sys.path.insert(0,str(ROOT))
    from pipeline.training import local_props

    data = (ROOT/"output/simready/prepared"/(SIMREADY.get(kind) or MEASURED[kind][0])/"model.glb").read_bytes()
    faces,colors = local_props._read_mesh(*local_props._chunks(data),max_vertices=100_000,max_texture_side=8192)
    faces = faces[...,[0,2,1]]*(1,1,-1)     # these files are z-up, unlike what the loader expects
    bins = np.round(colors/255*2).astype(int)
    parts = []
    for key in np.unique(bins,axis=0):
        mask = np.all(bins==key,axis=1)
        parts.append((faces[mask],tuple(colors[mask].mean(axis=0))))
    return parts


def export(folder, kinds):
    """Write the named kinds as ``<name>.glb`` where MORPHEUS_LOCAL_PROPS can list them."""
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    known = {**DEVELOPMENT,**HELD_OUT,**FRESH,**THIRD,"box":lambda: [box(BOX,(150,150,150),(0,0,BOX[2]/2))]}
    for kind in kinds:
        path = folder/(kind.replace(" ","-")+".glb")
        if kind in SIMREADY or kind in MEASURED:
            write(simready(kind),path)
        else:
            write(known[kind](),path)
    return folder


def asset_id(kind):
    return "local-"+kind.replace(" ","-")
