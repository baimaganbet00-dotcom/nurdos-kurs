"""python3 sound.py ev.json out.wav — all effects are synthesized"""
import sys,json,wave,numpy as np
SR=48000;D=5.0;N=int(SR*D);E=json.load(open(sys.argv[1]));rg=np.random.default_rng(7)
dry=np.zeros((N,2));wet=np.zeros((N,2))
def put(x,t,g=1,pan=0,send=.2):
    i=int(max(t,0)*SR);x=x[:N-i];a=(pan+1)*np.pi/4;s=np.stack([x*np.cos(a),x*np.sin(a)],1)*g
    dry[i:i+len(x)]+=s;wet[i:i+len(x)]+=s*send
T=lambda d:np.arange(int(SR*d))/SR
def band(x,lo,hi):
    f=np.fft.rfftfreq(len(x),1/SR);F=np.fft.rfft(x);F*=1/(1+(lo/np.maximum(f,1))**4)/(1+(f/hi)**4);return np.fft.irfft(F,len(x))
def sweep(d,f0,f1,q=.35):               # state-variable filter with moving centre
    n=rg.standard_normal(int(SR*d));o=np.empty_like(n);l=b=0.;f=2*np.sin(np.pi*np.geomspace(f0,f1,len(n))/SR)
    for i in range(len(n)):
        l+=f[i]*b;h=n[i]-l-q*b;b+=f[i]*h;o[i]=b
    return o/np.abs(o).max()
def whoosh(d,f0,f1,pk=.55):
    k=np.linspace(0,1,int(SR*d));return sweep(d,f0,f1)*np.where(k<pk,(k/pk)**2.2,((1-k)/(1-pk))**1.8)
def tone(f,d,dec,h=((1,1),)):
    t=T(d);return sum(a*np.sin(2*np.pi*f*m*t)*np.exp(-t*dec*m**.6) for m,a in h)*np.minimum(1,t/.002)
glass=((1,1),(2.76,.35),(5.4,.14))
def line(d):                             # telephone line tone, 425 Hz
    t=T(d);x=np.sin(2*np.pi*425*t)+.25*np.sin(2*np.pi*850*t)+.12*np.sin(2*np.pi*1275*t);return x*np.minimum(1,t/.006)*np.minimum(1,(d-t)/.008)
put(whoosh(.6,220,2400,.45),0,.36,.2,.35)
c=T(.12);put(np.sin(2*np.pi*150*c)*np.exp(-c*45),.5,.3)
put(whoosh(.5,260,3800,.6),E['phone']-.06,.38,0,.35)
cs=E['calls']
for i,(s,r) in enumerate(cs):
    if i:put(whoosh(.2,900,4200,.4),s-.12,.2,.2,.1)
    put(tone(1175,.25,22,glass),s-.02,.1,0,.3)                       # dial tap
    d=r-s-.09
    if i==0:put(line(.26),s+.05,.13);put(line(.2),s+.38,.13)         # ringing
    else:put(line(d),s+.05,.13)
    g=min(1,.8+.04*i);t=T(.16)                                       # rejected
    put(np.sin(2*np.pi*(62*t+50/30*(1-np.exp(-30*t))))*np.exp(-t*18),r,.6*g,0,.1)
    nx=cs[i+1][0] if i+1<len(cs) else E['freeze']
    for j in range(3):
        if r+.03+j*.085<nx-.06:put(line(.05),r+.03+j*.085,.2,0,.15)
    t=T(.14);put(np.sin(2*np.pi*np.cumsum(560*(.6+.4*np.minimum(1,t/.03)))/SR)*np.exp(-t*30),r+.06,.2,-.6 if i%2==0 else .6,.4)
for i,s in enumerate(E['stamps']):
    t=T(.08);put(band(rg.standard_normal(len(t)),300,3200)*np.exp(-t*70)+.7*np.sin(2*np.pi*140*t)*np.exp(-t*60),s+.05,.17,rg.uniform(-.4,.4),.25)
for i,k in enumerate(E['tiles']):put(tone([784,988,880,1175,1047,1319][i],.4,12,glass),k,.07,[-.7,.7,.7,-.7,.8,-.8][i],.5)
# riser -> impact
fz=E['freeze'];a=2.1;d=fz-a;k=np.linspace(0,1,int(SR*d))
put(sweep(d,250,6500,.5)*k**2.6,a,.3,0,.2)
ph=2*np.pi*np.cumsum(110*2**(k*2.2))/SR;put((np.sin(ph)+.4*np.sin(2.01*ph)+.25*np.sin(3*ph))*k**2.4*(.75+.25*np.sin(2*np.pi*np.cumsum(5+18*k)/SR)),a,.13,0,.2)
g=np.ones(N)                              # duck everything before the hit
i0=int(fz*SR);dry[i0:]*=0;wet[i0:]*=0
t=T(1.0);put(np.sin(2*np.pi*(46*t+70/22*(1-np.exp(-22*t))))*np.exp(-t*4.5),fz,.85,0,.1)
t=T(.35);put(band(rg.standard_normal(len(t)),120,2600)*np.exp(-t*14),fz,.5,0,.6)
t=T(.5);pd=2*np.pi*np.cumsum(520*np.exp(-t*4.2))/SR;put(np.sin(pd)*np.exp(-t*4),fz+.02,.2,0,.4)
# card, buzzing handset, hang-up and a dead line
put(whoosh(.3,300,2200,.5),E['card']-.08,.25,0,.4)
for j,f in enumerate((392,311.1)):put(tone(f,.6,7,((1,1),(2,.4),(3,.18),(4,.08))),E['card']+.1+j*.16,.25,0,.5)
t=T(E['off']-4.08);put((np.sign(np.sin(2*np.pi*78*t))*.5+np.sin(2*np.pi*156*t))*np.minimum(1,t/.02),4.06,.07,0,.1)
t=T(.1);put(band(rg.standard_normal(len(t)),500,4500)*np.exp(-t*110)+np.sin(2*np.pi*130*t)*np.exp(-t*40),E['off'],.6,0,.5)
for j in range(3):put(line(.09),E['off']+.13+j*.16,.13-.03*j,0,.35)
t=T(fz);pad=sum(np.sin(2*np.pi*f*t+i)*(.7+.3*np.sin(2*np.pi*(.3+.1*i)*t)) for i,f in enumerate((130.8,196,261.6,311.1)));put(pad*np.minimum(1,t/.5)*np.minimum(1,(fz-t)/.02),0,.022,0,.3)
# reverb
L=int(SR*1.3);tt=np.arange(L)/SR;M=N+L;out=dry.copy()
for ch in(0,1):
    ir=band(rg.standard_normal(L),250,6500)*np.exp(-tt*5.2);ir/=np.sqrt((ir**2).sum())
    out[:,ch]+=.6*np.fft.irfft(np.fft.rfft(wet[:,ch],M)*np.fft.rfft(ir,M),M)[:N]
out=np.tanh(out*1.25);out*=.89/np.abs(out).max();out[-2400:]*=np.linspace(1,0,2400)[:,None]
w=wave.open(sys.argv[2],'wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(SR);w.writeframes((out*32767).astype('<i2').tobytes())
for s in np.arange(0,5,.5):x=out[int(s*SR):int((s+.5)*SR)];print(s,round(20*np.log10(np.sqrt((x**2).mean())+1e-9),1),'dB peak',round(float(np.abs(x).max()),2))
