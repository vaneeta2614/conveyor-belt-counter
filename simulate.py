import cv2,numpy as np,json
rng=np.random.default_rng(0)
PX=8;W,H=640,240;fps=30
tex=np.full((H,4000,3),90,np.uint8)
for _ in range(1500):
    cv2.circle(tex,(int(rng.integers(4000)),int(rng.integers(H))),2,(130,130,130),-1)
corn=[[110,120],[560,140],[600,400],[40,370]]
M=cv2.getPerspectiveTransform(np.float32([[0,0],[W,0],[W,H],[0,H]]),np.float32(corn))
json.dump(corn,open('calib.json','w'))
cols=[(0,0,220),(0,200,230),(220,80,0),(0,180,0)]
# 8 objects: offsets behind the entry edge (px); two pairs touching
offs=[0,200,250,450,650,820,870,1100]
ys=[120,100,100,160,80,130,130,110]
w=cv2.VideoWriter('sim.mp4',cv2.VideoWriter_fourcc(*'mp4v'),fps,(640,480))
off=0.0
for f in range(690):
    sp=0 if (f<30 or 200<=f<260) else 10  # cm/s
    off+=sp*PX/fps
    s=int(off)
    top=np.roll(tex,s,axis=1)[:,:W].copy()
    for k,(o,y) in enumerate(zip(offs,ys)):
        x=int(off-o-60)
        cv2.circle(top,(x,y),25,cols[k%4],-1)
    light=1.0-0.2*(f>300)
    img=np.full((480,640,3),40,np.uint8)
    cv2.warpPerspective(top,M,(640,480),dst=img,borderMode=cv2.BORDER_TRANSPARENT)
    img=np.clip(img*light+rng.normal(0,3,img.shape),0,255).astype(np.uint8)
    w.write(img)
