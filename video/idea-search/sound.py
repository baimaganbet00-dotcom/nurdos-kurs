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
put(whoosh(.75,180,2600,.5),0,.42,-.25,.35)
c=T(.12);put(np.sin(2*np.pi*150*c)*np.exp(-c*45)+.3*band(rg.standard_normal(len(c)),1500,6000)*np.exp(-c*160),.6,.35)
put(whoosh(.55,300,4200,.55),E['phone']-.08,.4,.45,.35);put(tone(1318,.7,8,glass),E['phone']+.33,.09,.3,.7)
for i,k in enumerate(E['keys']+[E['enter']]):
    t=T(.07);last=i==len(E['keys']);x=band(rg.standard_normal(len(t)),1800,7500)*np.exp(-t*(150 if last else 210))+.55*np.sin(2*np.pi*(165 if last else 230+rg.uniform(-25,25))*t)*np.exp(-t*90)
    put(x,k,.42 if last else .24+.08*rg.random(),rg.uniform(-.35,.05),.1)
put(tone(880,.8,6,glass),E['enter']+.03,.12,0,.8);put(tone(1320,.8,6,glass),E['enter']+.1,.12,0,.8)
fl=E['flicks']
for i,f in enumerate(fl):
    d=max(.12,.32-.02*i);put(whoosh(d,700+90*i,3200+260*i,.35),f-.04,.17+.011*i,.4,.1)
    t=T(.03);put(np.sin(2*np.pi*(1500+70*i)*t)*np.exp(-t*220),f+.02,.2,.4,.1)
pent=[587,659,784,880,988,1175,1319,1568]
for i,k in enumerate(E['tiles']):
    t=T(.14);f=pent[i];put(np.sin(2*np.pi*np.cumsum(f*(.6+.4*np.minimum(1,t/.03)))/SR)*np.exp(-t*32),k,.2,[-.7,.7,0,-.7,.8,0,-.3,-.8][i],.4)
for i,k in enumerate(E['notes']):
    put(tone(1046*1.0595**i,.6,9,glass),k,.16,-.6,.5);put(tone(1568*1.0595**i,.7,9,glass),k+.075,.15,-.6,.5)
# riser -> impact
fz=E['freeze'];a=2.1;d=fz-a;k=np.linspace(0,1,int(SR*d))
put(sweep(d,250,6500,.5)*k**2.6,a,.3,0,.2)
ph=2*np.pi*np.cumsum(110*2**(k*2.2))/SR;put((np.sin(ph)+.4*np.sin(2.01*ph)+.25*np.sin(3*ph))*k**2.4*(.75+.25*np.sin(2*np.pi*np.cumsum(5+18*k)/SR)),a,.13,0,.2)
g=np.ones(N)                              # duck everything before the hit
i0=int(fz*SR);dry[i0:]*=0;wet[i0:]*=0
t=T(1.0);put(np.sin(2*np.pi*(46*t+70/22*(1-np.exp(-22*t))))*np.exp(-t*4.5),fz,.85,0,.1)
t=T(.35);put(band(rg.standard_normal(len(t)),120,2600)*np.exp(-t*14),fz,.5,0,.6)
t=T(.5);pd=2*np.pi*np.cumsum(520*np.exp(-t*4.2))/SR;put(np.sin(pd)*np.exp(-t*4),fz+.02,.2,0,.4)
# card + "nothing found"
put(whoosh(.3,300,2200,.5),E['card']-.08,.25,0,.4)
for j,f in enumerate((392,311.1)):put(tone(f,.75,6,((1,1),(2,.4),(3,.18),(4,.08))),E['card']+.12+j*.2,.27,0,.55)
for a,b in((4.12,4.17),(4.24,4.29)):      # lamp flicker
    t=T(b-a+.03);put(np.sign(np.sin(2*np.pi*100*t))*.3*np.exp(-t*20)+band(rg.standard_normal(len(t)),2500,9000)*.5*np.exp(-t*60),a,.17,0,.2)
t=T(.09);put(band(rg.standard_normal(len(t)),900,5000)*np.exp(-t*130)+np.sin(2*np.pi*190*t)*np.exp(-t*60),E['off'],.5,0,.6)
t=T(.5);put(np.sin(2*np.pi*np.cumsum(240*np.exp(-t*3.5))/SR)*np.exp(-t*5),E['off'],.2,0,.4)
# airy pad until the freeze
t=T(fz);pad=sum(np.sin(2*np.pi*f*t+i)*(.7+.3*np.sin(2*np.pi*(.3+.1*i)*t)) for i,f in enumerate((146.8,220,293.7,440)));put(pad*np.minimum(1,t/.5)*np.minimum(1,(fz-t)/.02),0,.022,0,.3)
# reverb
L=int(SR*1.3);tt=np.arange(L)/SR;M=N+L;out=dry.copy()
for ch in(0,1):
    ir=band(rg.standard_normal(L),250,6500)*np.exp(-tt*5.2);ir/=np.sqrt((ir**2).sum())
    out[:,ch]+=.6*np.fft.irfft(np.fft.rfft(wet[:,ch],M)*np.fft.rfft(ir,M),M)[:N]
out=np.tanh(out*1.25);out*=.89/np.abs(out).max();out[-2400:]*=np.linspace(1,0,2400)[:,None]
w=wave.open(sys.argv[2],'wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(SR);w.writeframes((out*32767).astype('<i2').tobytes())
for s in np.arange(0,5,.5):x=out[int(s*SR):int((s+.5)*SR)];print(s,round(20*np.log10(np.sqrt((x**2).mean())+1e-9),1),'dB peak',round(float(np.abs(x).max()),2))
