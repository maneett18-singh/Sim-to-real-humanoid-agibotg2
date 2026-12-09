"""Time-aligned prediction blending and acceleration-limited arm targets."""
import numpy as np

class ActionSmoother:
    def __init__(self,initial,low,high,weight=.5,acceleration=3.,dt=1/30):
        self.previous=np.asarray(initial).copy();self.velocity=np.zeros(14)
        self.low=low;self.high=high;self.weight=weight;self.acceleration=acceleration;self.dt=dt;self.future={}
    def add_prediction(self,frame,actions):
        self.future={t:a for t,a in self.future.items() if t>=frame}
        for offset,action in enumerate(actions):
            t=frame+offset;value=np.asarray(action,dtype=float).copy()
            if t in self.future:value[:14]=self.weight*value[:14]+(1-self.weight)*self.future[t][:14]
            self.future[t]=value
    def apply(self,frame,raw):
        blended=self.future.pop(frame,np.asarray(raw)).copy()
        error=np.clip(blended[:14],self.low,self.high)-self.previous
        speed=np.minimum(np.abs(error)/self.dt,np.sqrt(2*self.acceleration*np.abs(error)))
        desired=np.sign(error)*np.minimum(speed,1.8)
        velocity=np.clip(desired,self.velocity-self.acceleration*self.dt,self.velocity+self.acceleration*self.dt)
        target=np.clip(self.previous+velocity*self.dt,self.low,self.high)
        self.velocity=(target-self.previous)/self.dt;self.previous=target.copy()
        return target,blended
