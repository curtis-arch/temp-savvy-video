import numpy as np, soundfile as sf, librosa, json
from scipy.signal import butter, sosfilt
SR=48000; DUR=29.5; N=int(SR*DUR)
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
def seg(y,a,b=None): return y[:,int(a*SR):(int(b*SR) if b else None)]
def lp(y,hz): return sosfilt(butter(4,hz,'low',fs=SR,output='sos'),y,axis=1)
def pan(y,p):
    l=np.cos((p+1)*np.pi/4); r=np.sin((p+1)*np.pi/4); m=y.mean(0); return np.vstack([m*l*1.414,m*r*1.414])
bus={k:np.zeros((2,N)) for k in ["music","amb","fx"]}; cues=[]
def place(b,y,t,g,name):
    s=int(t*SR); e=min(N,s+y.shape[1]); bus[b][:,s:e]+=y[:,:e-s]*db(g); cues.append({"t":round(t,2),"sound":name,"gain_db":g})
m=load("music2"); m=m[:,:N]; m=fade(m,0.5,1.6); place("music",m,0,0,"score")
a=load("sfx_amb"); place("amb",fade(seg(a,0,21.8),1.5,0.6),0,12,"amb_exterior")
place("amb",lp(fade(seg(a,0,8.0),0.4,2.0),900),21.4,4,"amb_interior_muffled")
c=load("sfx_car"); c=fade(c,2.0,0.3); cut=int((5.5-1.6)*SR); c[:,:cut]=lp(c[:,:cut],1800)
place("fx",pan(c,0.2),1.6,3,"car_approach_stop")          # engine off (file 7.0) at 8.6, car stops 8.2
d=load("sfx_cardoor"); place("fx",pan(fade(seg(d,0,1.6),0,0.4),-0.1),9.72,-9,"car_door_open_offscreen")
h=load("sfx_heels")
place("fx",fade(seg(h,0,0.7),0,0.2),11.1,-8,"heel_on_paver_insert")
place("fx",fade(seg(h,0,3.95),0,0.15),15.11,-9,"heels_walk")
f=load("sfx_frontdoor"); place("fx",pan(f,0.15),19.26,6,"front_door")
place("fx",load("sfx_bloom"),21.54,-11,"bloom_transition")
place("fx",pan(load("sfx_keys"),0.05),21.3,5,"keys_on_counter")
w=load("sfx_wine"); place("fx",fade(seg(w,0.6,3.0),0.3,0.8),25.7,-4,"wine_swirl")
mix=bus["music"]+bus["amb"]+bus["fx"]
sf.write("mix_raw_v3.wav",mix.T,SR,subtype="FLOAT"); json.dump(cues,open("cues_v3.json","w"),indent=1)
print("peak",20*np.log10(np.abs(mix).max()))
