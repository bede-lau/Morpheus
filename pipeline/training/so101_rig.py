"""The SO-101 arm expressed in the robot-neutral interface: five joints and a one-sided rotating jaw.

Everything here uses only what a real arm has: its own geometry, its calibration and its joint encoders. The numbers
come from the pinned Menagerie model. ``tests/test_so101_rig.py`` checks them against that model.

Frames. The base frame has x forward, y left and z up, with its origin at the bottom of the arm's base. In the tool frame
y runs across the jaw, from the fixed pad to the moving one, z is up and x is level along the pads. The pads meet AHEAD
behind the tool point, which is where the shared grasp candidates and height maps expect them for a jaw of this size.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from .policy_interface import Rig, Setpoint

JOINTS = ("shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper")
LOW = np.array((-1.91986,-1.74533,-1.69,-1.65806,-2.74385,-.17453))
HIGH = np.array((1.91986,1.74533,1.69,1.65806,2.84121,1.74533))
JOINT_SPEED = 3.        # rad/s, about two thirds of the servo's no-load speed
MARGIN = .02            # rad kept free at every arm joint limit

PAN_X = .0388353        # pan axis, in front of the base origin
SHOULDER = (.0303992,.1166)     # shoulder lift axis: out from the pan axis, up from the base
UPPER,FORE,WRIST = .1160001,.1350001,.0611     # link lengths, and wrist flex axis to the gripper body
UPPER_ZERO = math.atan2(.11257,.028)        # direction of each link in the arm's plane at zero
FORE_ZERO = math.atan2(.0052,.1349)
ROLL_ZERO = .0486795     # the model's roll at which the jaw axis lies in the arm's plane
PAD = .093              # gripper body to the tool point, along the fingers
FIXED = -.0076          # inner face of the fixed pad, across the gripper body
PIVOT = (.0202,-.0234)  # jaw axis: across and along the gripper body
JAW_ARM = math.hypot(.012,.078)
JAW_ZERO = math.atan2(-.012,.078)
TIP = .00075            # radius of the contact beads on both tips

AHEAD = .011*.084/.104
JAW_MAX = .042          # half of the open gap: each pad appears to travel this far to the middle
MOUNT = .10             # height of the block the arm stands on, above the work surface
REACH = (.14,.31)       # tool distance from the pan axis
EASY = .20              # the distance at which every wrist angle has room
PAN_REACH = 1.75        # rad to either side
IN_VIEW = .115          # x of the nearest place where the camera sees all of a small object
NEAR_BASE = .16         # a way that passes closer than this to the pan axis can stop at a joint limit
FLOOR,CEILING = -MOUNT+.012,.075
# Outward lean of the fingers (degrees) by distance from the pan axis: the least that lets the arm lift straight up from
# the surface to the ceiling at every wrist angle. It depends on distance alone, so a straight lift never tilts what is held.
LEAN = ((.14,.18,.20,.23,.26,.28,.30,.31),(4.,4.,5.,10.,17.,24.,30.,33.))

# The hand around the point between its pads, with the jaw open and the fingers straight down: (center, half extents).
PALM = ((0.,-.0374,.0905),(.028,.033,.0425))
FIXED_FINGER = (((0.,-.0507,.0055),(.009,.0087,.0175)),((0.,-.056,.0355),(.017,.014,.0125)))
# The open jaw leans inward toward its hinge, so the space between the fingers narrows upward.
MOVING_FINGER = (((0.,.0395,.0215),(.0095,.0100,.0100)),((0.,.0270,.0470),(.024,.0185,.0155)))


def lean(radius):
    if radius<=LEAN[0][0]:
        return math.radians(LEAN[1][0])
    for i in range(1,len(LEAN[0])):
        if radius<=LEAN[0][i]:
            part = (radius-LEAN[0][i-1])/(LEAN[0][i]-LEAN[0][i-1])
            return math.radians(LEAN[1][i-1]+part*(LEAN[1][i]-LEAN[1][i-1]))
    return math.radians(LEAN[1][-1])


def gap(angle):
    """Clear width between the pads at a jaw angle."""
    return PIVOT[0]+JAW_ARM*math.sin(angle+JAW_ZERO)-TIP-FIXED


def jaw_angle(width):
    s = (width+FIXED+TIP-PIVOT[0])/JAW_ARM
    return float(np.clip(math.asin(np.clip(s,-1.,1.))-JAW_ZERO,LOW[5],HIGH[5]))


def _hand(x, y, z, pan, sin_tilt, cos_tilt, level, offset):
    """Finger direction, jaw axis and the position of the gripper body, all as plain numbers for speed."""
    fx,fy,fz = sin_tilt*math.cos(pan),sin_tilt*math.sin(pan),-cos_tilt
    along = level[0]*fx+level[1]*fy
    ax,ay,az = level[0]-along*fx,level[1]-along*fy,-along*fz
    size = math.sqrt(ax*ax+ay*ay+az*az)
    ax,ay,az = ax/size,ay/size,az/size
    return (fx,fy,fz),(ax,ay,az),(x-PAD*fx-offset*ax,y-PAD*fy-offset*ay,z-PAD*fz-offset*az)


def solve(tool, yaw, width):
    """Joint angles that put the tool point at ``tool`` with the pads ``width`` apart, and how far they miss the limits.

    The hand is offset by half the gap, so the point between the pads stays put while the one moving jaw closes.
    This runs on every physics step, so it uses no arrays until the end.
    """
    x,y,z,yaw = float(tool[0])-PAN_X,float(tool[1]),float(tool[2]),float(yaw)
    tilt = lean(math.hypot(x,y))
    s,c = math.sin(tilt),math.cos(tilt)
    level = -math.sin(yaw),math.cos(yaw)
    x,y = x-AHEAD*level[1],y+AHEAD*level[0]
    pan = math.atan2(y,x)
    offset = FIXED+float(width)/2
    for _ in range(12):
        _,_,hand = _hand(x,y,z,pan,s,c,level,offset)
        turn = math.remainder(math.atan2(hand[1],hand[0])-pan,2*math.pi)
        pan += turn
        if abs(turn)<1e-9:
            break
    (fx,fy,fz),(ax,ay,az),hand = _hand(x,y,z,pan,s,c,level,offset)
    r = math.hypot(hand[0]-WRIST*fx,hand[1]-WRIST*fy)-SHOULDER[0]
    h = hand[2]-WRIST*fz-SHOULDER[1]
    reach = math.hypot(r,h)
    bend = (UPPER**2+reach**2-FORE**2)/(2*UPPER*max(reach,1e-9))
    upper = math.atan2(h,r)+math.acos(min(1.,max(-1.,bend)))
    fore = math.atan2(h-UPPER*math.sin(upper),r-UPPER*math.cos(upper))
    lift = UPPER_ZERO-upper
    elbow = FORE_ZERO-fore-lift
    flex = math.pi/2-tilt-lift-elbow
    # At zero roll the jaw opens away from the arm, in the arm's own plane.
    bx,by,bz = c*math.cos(pan),c*math.sin(pan),s
    turned = (ay*bz-az*by)*fx+(az*bx-ax*bz)*fy+(ax*by-ay*bx)*fz
    roll = math.atan2(turned,bx*ax+by*ay+bz*az)+ROLL_ZERO
    return np.array((-pan,lift,elbow,flex,roll)),abs(bend)-1.


def within(joints):
    return bool(np.all(joints>=LOW[:5]+MARGIN) and np.all(joints<=HIGH[:5]-MARGIN))


def width(jaw):
    """Gap between the pads for a jaw closure in the interface's terms."""
    return 2*(JAW_MAX-jaw)


@dataclass(frozen=True)
class So101Rig(Rig):
    geometry: tuple = ()        # every number above that changes what the hand does, so datasets can be told apart
    # Frames by which the hand trails its command: these servos follow almost at once. It does not change what the hand does.
    trail: float = field(default=0.,repr=False)

    mirrored = False
    depth = .044
    rise = .105
    turns = tuple(math.radians(s*a) for a in (15,30,45,60,75,90) for s in (1,-1))

    def hand(self, tool, yaw):
        x,y = tool[0]-PAN_X,tool[1]
        tilt = lean(math.hypot(x,y))
        heading = math.atan2(y,x)-yaw
        ox,oy = math.cos(heading),math.sin(heading)
        c,s = math.cos(tilt),math.sin(tilt)
        # The fingers' tips swing outward and the housing swings back.
        turn = np.array(((1+(c-1)*ox*ox,(c-1)*ox*oy,-s*ox),((c-1)*ox*oy,1+(c-1)*oy*oy,-s*oy),(s*ox,s*oy,c)))
        back = np.array((AHEAD,0.,0.))
        return tuple((tuple(turn@(center+back)-back),tuple(np.abs(turn)@half)) for center,half in self.boxes)

    def on_hand(self, points, tool, yaw, jaw, margin):
        """Boolean per point in the tool frame: is it on the arm, with the jaw closed by ``jaw``?

        The points are brought to the hand as ``boxes`` describes it, upright with the jaw open.
        """
        points = np.asarray(points,dtype=float).reshape(-1,3)
        c,s = math.cos(yaw),math.sin(yaw)
        base = points@np.array(((c,s,0.),(-s,c,0.),(0.,0.,1.)))         # from the tool point, along the base's axes
        tilt = lean(math.hypot(tool[0]-PAN_X,tool[1]))
        pan = -solve(tool,yaw,width(jaw))[0][0]
        down,across,_ = _hand(0.,0.,0.,pan,math.sin(tilt),math.cos(tilt),(-s,c),0.)
        up,across = -np.array(down),np.array(across)
        axes = np.stack((np.cross(across,up),across,up),axis=1)
        # The hand leans about the point between its pads, and all of it shifts as its one jaw closes.
        upright = (base+AHEAD*np.array((c,s,0.)))@axes-(AHEAD,jaw,0.)
        turn = jaw_angle(width(0.))-jaw_angle(width(jaw))
        hinge = np.array((PIVOT[0]-FIXED-JAW_MAX,PAD+PIVOT[1]))
        y,z = (upright[:,1:]-hinge).T
        c,s = math.cos(turn),math.sin(turn)
        opened = np.column_stack((upright[:,0],c*y-s*z+hinge[0],s*y+c*z+hinge[1]))
        hit = np.zeros(len(points),bool)
        still = 1+len(FIXED_FINGER)
        for i,(center,half) in enumerate(self.boxes):
            hit |= np.all(np.abs((upright if i<still else opened)-center)<np.add(half,margin),axis=1)
        base = base+np.asarray(tool)
        for center,axes,half in self.arm(tool,yaw):
            hit |= np.all(np.abs((base-center)@axes)<np.add(half,margin),axis=1)
        return hit

    def arm(self, tool, yaw):
        """The links behind the hand, from the commanded pose and the arm's own geometry."""
        joints,_ = solve(tool,yaw,2*JAW_MAX)
        pan,upper = -joints[0],UPPER_ZERO-joints[1]
        fore = FORE_ZERO-joints[1]-joints[2]
        at = np.array((SHOULDER[0],SHOULDER[1]))
        points = [np.array((SHOULDER[0]-.03,0.)),at,at+UPPER*np.array((math.cos(upper),math.sin(upper)))]
        points.append(points[-1]+FORE*np.array((math.cos(fore),math.sin(fore))))
        tilt = lean(math.hypot(tool[0]-PAN_X,tool[1]))
        points.append(points[-1]+(WRIST+.02)*np.array((math.sin(tilt),-math.cos(tilt))))
        out = np.array((math.cos(pan),math.sin(pan),0.))
        side = np.array((-out[1],out[0],0.))
        solids = []
        for a,b in zip(points,points[1:]):
            way = (b-a)/np.linalg.norm(b-a)
            along = way[0]*out+np.array((0.,0.,way[1]))
            middle = (a+b)/2
            center = np.array((PAN_X,0.,0.))+middle[0]*out+np.array((0.,0.,middle[1]))
            solids.append((center,np.stack((along,side,np.cross(along,side)),axis=1),
                           np.array((np.linalg.norm(b-a)/2+.025,.038,.034))))
        return tuple(solids)

    def reaches(self, grasps):
        grasps = np.asarray(grasps,dtype=float).reshape(-1,4)
        x,y = grasps[:,0]-PAN_X,grasps[:,1]
        radius,z = np.hypot(x,y),grasps[:,2]
        ok = ((radius>=REACH[0]-1e-9)&(radius<=REACH[1]+1e-9)&(np.abs(np.arctan2(y,x))<=PAN_REACH)
              &(z+self.rise<=self.high[2]+1e-9))
        # Leaning brings a corner of the fingertip down. Keep it off the surface the arm stands over.
        tilt = np.radians(np.interp(radius,*LEAN))
        ok &= z+MOUNT>=.012*np.cos(tilt)+.009*np.sin(tilt)+.001
        # The hand shifts while the jaw closes. The arm comes down from the ceiling and lifts toward it.
        for i in np.flatnonzero(ok):
            (x,y,z,yaw),lifted = grasps[i],self.high[2]
            back = self.aside((x,y,z))      # it draws back with the wrist as it is
            ok[i] = all(miss<=0. and within(joints) for joints,miss in
                        (solve((*at,h),yaw,w) for at,h,w in (((x,y),z,2*JAW_MAX),((x,y),z,.01),((x,y),lifted,2*JAW_MAX),
                                                             ((x,y),lifted,.01),(back,lifted,2*JAW_MAX))))
        return ok

    def nearest(self, tool):
        x,y = tool[0]-PAN_X,tool[1]
        radius = float(np.clip(math.hypot(x,y),*REACH))
        angle = float(np.clip(math.atan2(y,x),-PAN_REACH,PAN_REACH))
        return np.array((PAN_X+radius*math.cos(angle),radius*math.sin(angle),np.clip(tool[2],self.low[2],self.high[2])))

    def route(self, start, goal):
        """Straight, or around the arm's own base when the straight way passes too close to it."""
        a,b = np.subtract(start[:2],(PAN_X,0.)),np.subtract(goal[:2],(PAN_X,0.))
        way = b-a
        part = float(np.clip(-(a@way)/max(way@way,1e-12),0.,1.))
        if np.linalg.norm(a+part*way)>=min(NEAR_BASE,np.linalg.norm(a),np.linalg.norm(b))-1e-9:
            return (tuple(goal[:2]),)
        (r,p),(s,q) = ((float(np.linalg.norm(v)),math.atan2(v[1],v[0])) for v in (a,b))
        steps = max(1,math.ceil(abs(q-p)/.15))
        points = [(PAN_X+(r+(s-r)*i/steps)*math.cos(p+(q-p)*i/steps),(r+(s-r)*i/steps)*math.sin(p+(q-p)*i/steps))
                  for i in range(1,steps)]
        return (*points,tuple(goal[:2]))

    def detour(self, start, goal):
        """The fingers lean more further out, which tips what they carry, and the camera's view ends close to the base."""
        tipped = abs(lean(math.hypot(goal[0]-PAN_X,goal[1]))-lean(math.hypot(start[0]-PAN_X,start[1])))
        return .3*tipped+4*max(0.,IN_VIEW-goal[0])

    def aside(self, tool):
        angle = math.atan2(tool[1],tool[0]-PAN_X)
        return PAN_X+REACH[0]*math.cos(angle),REACH[0]*math.sin(angle)

    def wind(self, grasp):
        """The same grasp with its yaw written as the turn that the wrist roll can reach without crossing its end stop."""
        x,y,_,yaw = grasp
        middle = math.atan2(y,x-PAN_X)+math.pi/2-math.pi
        return middle+math.remainder(yaw-middle,2*math.pi)

    def pace(self, current, following, dt):
        """Keep to the annulus the arm can reach, away from the roll end stop, and to what its slowest joint can follow."""
        start = pose(current)

        heading = math.atan2(current.tool[1],current.tool[0]-PAN_X)
        easy = np.array((PAN_X+EASY*math.cos(heading),EASY*math.sin(heading),current.tool[2]))-current.tool
        easy *= min(1.,self.speed*dt/max(np.linalg.norm(easy),1e-9))

        def between(part, move, turn):
            way = easy if move is None else move*np.subtract(following.tool,current.tool)
            tool = self.nearest(np.add(current.tool,part*way))
            return Setpoint(tuple(map(float,tool)),current.yaw+part*turn*(following.yaw-current.yaw),
                            current.jaw+part*(following.jaw-current.jaw),following.phase)

        # Moving and turning together can meet a joint limit even when both ends are clear of it. Then do one at a time,
        # or turn while heading for the middle of the reach.
        for move,turn in ((1.,1.),(1.,0.),(0.,1.),(None,1.),(None,0.)):
            part = 1.
            for _ in range(8):
                step = between(part,move,turn)
                there = pose(step)
                worst = max(float(np.max(np.abs(there-start)))/(JOINT_SPEED*dt),
                            math.dist(step.tool,current.tool)/(self.speed*dt+1e-9))
                if worst<=1.:
                    if within(there[:5]):
                        return step
                    break
                part *= .97/worst
        return Setpoint(current.tool,current.yaw,current.jaw,following.phase)


def pose(setpoint):
    """All six joint angles for a setpoint, before any clamping."""
    gap_now = width(setpoint.jaw)
    return np.array((*solve(setpoint.tool,setpoint.yaw,gap_now)[0],jaw_angle(gap_now)))


SO101 = So101Rig(
    name="so101",low=(PAN_X-.06,-REACH[1],FLOOR),high=(PAN_X+REACH[1],REACH[1],CEILING),
    jaw_max=JAW_MAX,speed=.30,yaw_speed=2.5,jaw_speed=.08,opening=2*JAW_MAX,
    boxes=tuple(((c[0]-AHEAD,*c[1:]),h) for c,h in (PALM,*FIXED_FINGER,*MOVING_FINGER)),home=(PAN_X+REACH[0],0.,CEILING-.003),
    geometry=(REACH,PAN_REACH,LEAN,MOUNT,PAD,PIVOT,JAW_ARM,JOINT_SPEED))
