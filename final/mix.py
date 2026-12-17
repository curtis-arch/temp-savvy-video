import numpy as np, soundfile as sf, librosa, json
from scipy.signal import butter, sosfilt
import sys
MUSIC=sys.argv[1] if len(sys.argv)>1 else "music"
SR=48000; DUR=29.0; N=int(SR*DUR)
def load(n):
    y,_=librosa.load(f"audio/{n}.mp3",sr=SR,mono=False)
    if y.ndim==1: y=np.vstack([y,y])
    return y
def db(x): return 10**(x/20)
def fade(y,fi=0.0,fo=0.0):
    y=y.copy(); n=y.shape[1]
    if fi>0: k=min(n,int(fi*SR)); y[:,:k]*=np.linspace(0,1,k)
    if fo>0: k=min(n,int(fo*SR)); y[:,n-k:]*=np.linspace(1,0,k)
    return y
def seg(y,a,b=None): return y[:,int(a*SR): (int(b*SR) if b else None)]
def lp(y,hz): return sosfilt(butter(4,hz,'low',fs=SR,output='sos'),y,axis=1)
def pan(y,p):  # p -1..1
    l=np.cos((p+1)*np.pi/4); r=np.sin((p+1)*np.pi/4); m=y.mean(0); return np.vstack([m*l*1.414,m*r*1.414])
bus={k:np.zeros((2,N)) for k in ["music","amb","fx"]}
cues=[]
def place(b,y,t,gain,name):
    s=int(t*SR); e=min(N,s+y.shape[1]); bus[b][:,s:e]+=y[:,:e-s]*db(gain); cues.append({"t":round(t,2),"sound":name,"gain_db":gain})
# music: full, fade tail with picture
m=load(MUSIC); m=m[:,:N]; m=fade(m,0.5,2.2); place("music",m,0,0,"score")
# exterior ambience 0 -> 19.7, then muffled interior tail
a=load("sfx_amb"); ext=fade(seg(a,0,19.9),1.5,0.6); place("amb",ext,0,12,"amb_exterior")
inn=lp(fade(seg(a,0,9.5),0.4,2.0),900); place("amb",inn,19.5,4,"amb_interior_muffled")
# car approach: engine-off at file 7.0 -> film 9.9 ; distant (lowpassed) during aerial
c=load("sfx_car"); c=fade(c,2.5,0.3)
cut=int((6.0-2.9)*SR)   # before film 6.0 (aerial) the car is far: lowpass the head
c[:, :cut]=lp(c[:, :cut],1800)
place("fx",pan(c,-0.25),2.9,3,"car_approach_stop")
# car door open (click portion only) -> she steps out
d=load("sfx_cardoor"); place("fx",pan(fade(seg(d,0,1.6),0,0.4),-0.2),10.3,-9,"car_door_open")
# heels: two steps stepping out, then the walk
h=load("sfx_heels")
place("fx",pan(fade(seg(h,0.0,1.4),0,0.3),-0.1),11.0,-11,"heels_stepout")
place("fx",fade(seg(h,0.0,3.25),0,0.15),15.05,-9,"heels_walk")
place("fx",fade(seg(h,3.5,4.3),0,0.2),18.1,-12,"heels_at_door")
# front door handle + swing
f=load("sfx_frontdoor"); place("fx",pan(f,0.2),18.75,6,"front_door")
# warm bloom transition, peak (file 0.95) on the white at 19.66
bl=load("sfx_bloom"); place("fx",bl,18.71,-11,"bloom_transition")
# keys + bag on the island, main drop (file 1.7) at 20.4
k=load("sfx_keys"); place("fx",pan(k,0.05),18.7,5,"keys_on_counter")
# wine: soft glass sound only after the clink (swirl), very low
w=load("sfx_wine"); place("fx",fade(seg(w,0.6,3.0),0.3,0.8),24.3,-2,"wine_swirl")
# light music dip under the car + door moments for clarity (-2 dB)
env=np.ones(N); t=np.arange(N)/SR
dip=((t>8.5)&(t<12.0)); env[dip]=db(-2)
env=np.convolve(env,np.ones(4800)/4800,mode='same'); bus["music"]*=env
mixd=bus["music"]+bus["amb"]+bus["fx"]
for k,v in bus.items(): sf.write(f"out_{k}.wav",v.T,SR,subtype="FLOAT")
sf.write("mix_raw.wav",mixd.T,SR,subtype="FLOAT")
json.dump(cues,open("cues_sounded.json","w"),indent=1)
print("peak",20*np.log10(np.abs(mixd).max()))
