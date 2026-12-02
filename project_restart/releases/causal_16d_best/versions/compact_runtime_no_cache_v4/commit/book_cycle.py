"""Evaluate the original twenty-tick book response using a bounded causal prefix."""
import numpy as np


class BookCycle:
    def __init__(self,shift,market,stocks):
        self.shift=int(shift)
        self.market=market
        self.stocks=stocks
        self.total=np.zeros((81,50,7),np.float64)

    def predict(self,raw,t):
        frame=raw.astype(np.float16,copy=False)
        def f(k):
            return np.arcsinh(frame[:,k].astype(np.float32))
        r=frame[:,0].astype(np.float32)-.00136
        now=np.tanh(np.stack((f(0),f(11),f(14),f(21),f(26)-f(38),f(41)-f(42),f(50)-f(51),
                              f(54)-f(55),f(77)-f(78)),axis=1))
        n=t+1
        small=now[:,[0,1,5,7,8]]
        self.total[n%81]=self.total[t%81]+np.column_stack((small,r,r*r))
        def avg(w,i):
            left=max(0,n-w)
            return ((self.total[n%81,:,i]-self.total[left%81,:,i])/(n-left)).astype(np.float32)
        rv=np.sqrt(.25+avg(80,6))
        slow=avg(40,slice(0,5))
        b=np.concatenate((now,avg(6,slice(0,5))-slow,slow,np.tanh(avg(20,5)*4/rv)[:,None],
                          now[:,[1,4,5,7,8]]*np.tanh(np.log(rv))[:,None]),axis=-1)
        mean=b.mean(0)
        phase=(t-int(t>=2401)*self.shift)%20
        local=(b-mean)@self.stocks[phase]
        return (.30*(np.r_[1.,mean.astype(float)]@self.market[phase]+local-local.mean(0))).astype(np.float32)
