"""Short outlets after a predicted, safe first touch. Team coordinates attack +x."""
import math
from dataclasses import dataclass
from ..soccer_framework import Pose2D
from ..tactics.competitive import ActionChoice, arrival_time, distance, valid_pose
from ..tactics.geometry import clamp, normalize_angle
from .box_cover import BoxCoverPlaybook
from .playbook import RoleAssignment


def bearing(a,b):
    return math.atan2(b.y-a.y,b.x-a.x)


@dataclass
class Outlet:
    sender: int
    receiver: int
    origin: Pose2D
    target: Pose2D
    style: str
    start: float
    moving: bool=False


class ShortOutlet(BoxCoverPlaybook):
    def reset(self):
        super().reset()
        self.pending=self.committed=self.runner=None
        self.recent=None
        self.previous_sample=None
        self.speed=(0.,0.)
        self.cooldown=-math.inf
        self.style=None

    def observe(self,context,now,statuses):
        super().observe(context,now,statuses)
        b=context.ball
        if b is None or self.last_ball is None:return
        stamp=b.last_seen_at
        sample=self.previous_sample
        if sample and stamp==sample[0]:return
        if sample:
            t,x,y=sample
            if .012<=stamp-t<=.38:
                vx,vy=(b.x-x)/(stamp-t),(b.y-y)/(stamp-t)
                if math.hypot(vx,vy)<=8:
                    self.speed=(.58*vx+.42*self.speed[0],.58*vy+.42*self.speed[1])
                else:self.speed=(0.,0.)
            else:self.speed=(0.,0.)
        self.previous_sample=(stamp,b.x,b.y)

    def touch_point(self,ball,passer):
        vx,vy=self.speed
        t=clamp(arrival_time(passer,ball,self.kit.config),.06,.78)
        # Short projection approximates drag; revise ETA once for an incoming ball.
        def forecast(dt):
            scale=dt/(1+.55*dt)
            return Pose2D(ball.x+vx*scale,ball.y+vy*scale)
        t=clamp(arrival_time(passer,forecast(t),self.kit.config),.06,.84)
        first=forecast(t)
        return first,t

    def select_target(self,first,eta,passer,runner,opponents):
        conf=self.kit.config
        def score(target,style):
            length=distance(first,target)
            if not 1.05<=length<=3.5 or target.x<first.x+.48 or abs(target.y)>3.83:return None
            if style=='lead' and target.x<runner.x+.38:return None
            yaw=abs(normalize_angle(bearing(first,target)-passer.theta))
            if yaw>1.17:return None
            flight=.60*length
            ours=arrival_time(runner,target,conf)
            enemy=min((arrival_time(o,target,conf) for o in opponents),default=15.)
            if ours>eta+flight+.36 or enemy<max(eta+flight,ours)+.30:return None
            for o in opponents:
                dx,dy=target.x-first.x,target.y-first.y
                u=clamp(((o.x-first.x)*dx+(o.y-first.y)*dy)/length**2,.08,.93)
                cut=Pose2D(first.x+dx*u,first.y+dy*u)
                if distance(o,cut)<.50 or arrival_time(o,cut,conf)<eta+flight*u+.18:return None
            return .57*(target.x-first.x)-.40*ours-.50*yaw+.18*min(3,enemy-ours)-.15*abs(normalize_angle(runner.theta-bearing(target,Pose2D(7,0))))
        choices=[]
        dy=1 if runner.y>=first.y else -1
        for style,dxs in [('lead',(.55,1.05)),('meet',(-.48,0.))]:
            for dx in dxs:
                for shift in (0.,.40*dy,-.40*dy):
                    p=self.kit.field.clamp_inside_field(Pose2D(runner.x+dx,runner.y+shift))
                    q=score(p,style)
                    if q is not None:choices.append((q,p,style))
        if not choices:return None
        best=max(choices,key=lambda r:r[0])
        if self.recent and self.recent.receiver==self.runner:
            old=self.recent
            val=score(old.target,old.style)
            if val is not None and val>=best[0]-.24:return old.target,old.style
        return best[1:]

    def accepted(self,pid):
        if not self.pending or self.pending.sender!=pid or self.committed:return False
        self.committed=self.pending
        self.committed.start=self.now
        self.committed.origin=Pose2D(self.last_ball.x,self.last_ball.y)
        return True

    def stop_outlet(self):
        self.pending=self.committed=self.recent=None
        self.cooldown=self.now+.65

    def play_pass(self,roles,k,ball):
        self.runner=k.receiver
        self.style=k.style
        self.owner=k.sender
        mapping=dict(roles.by_player)
        mapping[k.sender]='chaser';mapping[k.receiver]='supporter'
        self.actions[k.sender]=ActionChoice('direct',k.target,1.)
        self.targets[k.sender]=self.kit.motion.approach_target(ball,bearing(ball,k.target),.28)
        self.targets[k.receiver]=Pose2D(k.target.x,k.target.y,bearing(k.target,Pose2D(7.,0.)))
        self.reasons[k.sender]='outlet approach direct'
        self.reasons[k.receiver]='outlet '+k.style
        self.phase='locked' if self.committed else 'early'
        return RoleAssignment(mapping)

    def assign_roles(self,context):
        roles=super().assign_roles(context)
        self.runner=self.pending=self.style=None
        ball=context.ball; owner=self.owner
        keeper=self.kit.config.goalkeeper_player_id()
        fields=[i for i in roles.by_player if i!=keeper]
        if (not self.actions or not self.open_play(context) or self.recovering or
                len(fields)!=2 or owner not in fields or not self.available(keeper,context) or self.in_danger(ball,context)):
            if self.committed:self.stop_outlet()
            return roles
        opp=[r.pose for r in context.opponents.values() if valid_pose(r.pose)]
        if not opp:return roles
        if self.committed:
            k=self.committed;src=context.teammates[k.sender].pose;dst=context.teammates[k.receiver].pose
            dx,dy=k.target.x-k.origin.x,k.target.y-k.origin.y
            length=max(.01,math.hypot(dx,dy))
            bx,by=ball.x-k.origin.x,ball.y-k.origin.y
            prog=(bx*dx+by*dy)/length
            lateral=abs(bx*dy-by*dx)/length
            k.moving|=prog>.32
            opponent=min(distance(o,ball) for o in opp)
            if (self.now-k.start>4.6 or (not k.moving and self.now-k.start>1.8) or
                    lateral>.65 or prog<-.28 or opponent+.18<min(distance(src,ball),distance(dst,ball)) and opponent<.65):
                self.stop_outlet();return roles
            if k.moving:
                if distance(dst,ball)<.52 and opponent>distance(dst,ball)+.18:
                    self.stop_outlet()
                    return roles
                vx,vy=self.speed
                self.runner=k.receiver;self.style=k.style;self.phase='meet'
                self.targets[k.receiver]=self.kit.field.clamp_inside_field(Pose2D(ball.x+clamp(vx*.35,-.65,.65),ball.y+clamp(vy*.35,-.65,.65),bearing(dst,ball)))
                self.targets[k.sender]=Pose2D(src.x,src.y,bearing(src,ball))
                mp=dict(roles.by_player);mp[k.receiver]=mp[k.sender]='supporter'
                return RoleAssignment(mp)
            return self.play_pass(roles,k,ball)
        if self.now<self.cooldown or ball.x>=-.10 or self.actions[owner].kind=='shot':return roles
        src=context.teammates[owner].pose
        rec=next(i for i in fields if i!=owner)
        dst=context.teammates[rec].pose
        first,eta=self.touch_point(ball,src)
        rival=min(arrival_time(o,first,self.kit.config) for o in opp)
        risk=(self.in_danger(first,context) or abs(first.y)>4.12 or
              (distance(ball,first)>.65 and (abs(normalize_angle(bearing(src,first)-src.theta))>1.18 or rival<eta+.90)) or
              (self.speed[0]<-.9 and first.x<ball.x-.34 and first.x<-1.3))
        if risk or rival<=eta+.14:
            self.recent=None
            return roles
        self.runner=rec
        picked=self.select_target(first,eta,src,dst,opp) if rival>eta+.45 and distance(src,first)<1.65 else None
        if picked is None:
            self.recent=None
            # During a contest, open a short lateral option without abandoning goal-side cover.
            if rival>eta+.14 and abs(dst.x-ball.x)<1.9:
                self.targets[rec]=self.kit.field.clamp_inside_field(Pose2D(min(dst.x,ball.x-.25),ball.y+(1 if dst.y>=ball.y else -1)*1.05,bearing(dst,ball)))
                self.phase='width'
            return roles
        target,style=picked
        k=Outlet(owner,rec,Pose2D(ball.x,ball.y),target,style,self.now)
        self.pending=self.recent=k
        return self.play_pass(roles,k,ball)

