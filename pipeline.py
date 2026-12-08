"""Keras CNN, image validation and lazy batch generation."""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
import keras
CLASSES=('Cat','Dog'); SIZE=64; SEED=42

def load_image(path):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
        if min(im.size)<8: raise ValueError('Image is too small')
        return np.asarray(im.resize((SIZE,SIZE),Image.Resampling.BILINEAR),dtype=np.float32)

def curate(root):
    groups={}; invalid=total=0
    for label,name in enumerate(CLASSES):
        folder=Path(root)/name
        if not folder.is_dir(): raise ValueError(f'Missing folder: {folder}')
        for p in sorted(folder.rglob('*')):
            if not p.is_file(): continue
            total+=1
            try:
                with Image.open(p) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB')
                    if min(im.size)<8: raise ValueError('Too small')
                    key=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                groups.setdefault(key,[]).append((str(p),label))
            except (OSError,ValueError,Image.DecompressionBombError): invalid+=1
    rows=[]; duplicates=conflicts=0
    for group in groups.values():
        if len({y for _,y in group})>1: conflicts+=len(group); continue
        rows.append(group[0]); duplicates+=len(group)-1
    if min(sum(y==i for _,y in rows) for i in range(2))<10: raise ValueError('Need at least 10 distinct valid images per class')
    return rows,dict(raw=total,invalid=invalid,duplicates=duplicates,conflicting=conflicts,clean=len(rows))

def split_rows(rows):
    train,rest=train_test_split(rows,test_size=.30,stratify=[y for _,y in rows],random_state=SEED)
    val,test=train_test_split(rest,test_size=.50,stratify=[y for _,y in rest],random_state=SEED)
    return train,val,test

class ImageBatches(keras.utils.PyDataset):
    def __init__(self,rows,batch_size=32,shuffle=False,**kwargs):
        super().__init__(**kwargs); self.rows=list(rows); self.batch_size=batch_size; self.shuffle=shuffle
        self.rng=np.random.default_rng(SEED); self.order=np.arange(len(rows))
        if shuffle: self.rng.shuffle(self.order)
    def __len__(self): return int(np.ceil(len(self.rows)/self.batch_size))
    def __getitem__(self,i):
        selected=[self.rows[j] for j in self.order[i*self.batch_size:(i+1)*self.batch_size]]
        return np.stack([load_image(p) for p,_ in selected]),np.array([y for _,y in selected],dtype=np.float32).reshape(-1,1)
    def on_epoch_end(self):
        if self.shuffle: self.rng.shuffle(self.order)

def build_model():
    L=keras.layers
    model=keras.Sequential([L.Input((SIZE,SIZE,3)),L.Rescaling(1./255),L.RandomFlip('horizontal'),L.RandomRotation(.07),L.RandomZoom(.1),L.RandomContrast(.12),L.Conv2D(16,3,padding='same',activation='relu'),L.MaxPooling2D(),L.Conv2D(32,3,padding='same',activation='relu'),L.MaxPooling2D(),L.Conv2D(64,3,padding='same',activation='relu'),L.MaxPooling2D(),L.Flatten(),L.Dense(64,activation='relu'),L.Dropout(.25),L.Dense(1,activation='sigmoid')])
    model.compile(optimizer=keras.optimizers.Adam(.001),loss='binary_crossentropy',metrics=['accuracy'])
    return model

def predict_image(model,path):
    p=float(np.asarray(model.predict(load_image(path)[None],verbose=0)).reshape(-1)[0])
    if not np.isfinite(p) or not 0<=p<=1: raise ValueError('Invalid model output')
    return dict(label=CLASSES[int(p>=.5)],dog_score=p,cat_score=1-p)
