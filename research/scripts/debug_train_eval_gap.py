import sys, numpy as np, torch
sys.path.insert(0, r"C:\Users\AK\Documents\FYP\research")
from sfegat import fasttrain as ft
from sklearn.model_selection import StratifiedKFold
torch.set_num_threads(2)
cfg={"features":{"log10":True,"standardize":"channel_band"},"graph":{"tau":0.3,"eta":0.5},
     "model":{"dropout":0.5,"root":True,"readout":"flatten"},"train":{"lr":0.01,"weight_decay":1e-3,"batch_size":64,"epochs":30}}
T=ft.load_session(8,"T",cfg); y=T["y"].numpy()
tr,va=list(StratifiedKFold(4,shuffle=True,random_state=0).split(y,y))[0]
a,b=ft.subset(T,tr),ft.subset(T,va); sc=ft.fit_scaler(a,cfg); a,b=ft.apply_scaler(a,sc,cfg),ft.apply_scaler(b,sc,cfg)
ft.seed_all(0); m=ft.fit(ft.make_model(cfg),a,cfg,0)
print("eval-mode train acc", (ft.predict(m,a).argmax(1)==a["y"].numpy()).mean(), "val", (ft.predict(m,b).argmax(1)==b["y"].numpy()).mean())
# train-mode predictions (BN batch stats) on val
m.train(); f=ft.flatten(b)
with torch.no_grad(): o=m(f["x"],f["conn"],f["w"])
print("train-mode val acc", (o.argmax(1).numpy()==b["y"].numpy()).mean())
# feature sanity: linear model on the exact same tensors
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
Xa=a["x"].reshape(len(tr),-1).numpy(); Xb=b["x"].reshape(len(va),-1).numpy()
print("sLDA on same tensors", (LDA(solver="lsqr",shrinkage="auto").fit(Xa,a["y"]).predict(Xb)==b["y"].numpy()).mean())
