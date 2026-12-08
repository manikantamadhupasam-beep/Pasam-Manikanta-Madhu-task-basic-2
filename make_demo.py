"""Original artificial cartoon patterns, for software testing only."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
import shutil

def generate(root='data/demo',n=80):
    rng=np.random.default_rng(42)
    for label in ['Cat','Dog']:
        folder=Path(root)/label; folder.mkdir(parents=True,exist_ok=True)
        for i in range(n):
            im=Image.new('RGB',(96,96),tuple(map(int,rng.integers(185,240,3)))); d=ImageDraw.Draw(im)
            x,y=map(int,rng.integers(-5,6,2)); color=tuple(map(int,rng.integers(80,160,3)))
            if label=='Cat':
                d.polygon([(19+x,39+y),(20+x,11+y),(42+x,29+y)],fill=color)
                d.polygon([(54+x,29+y),(76+x,11+y),(77+x,39+y)],fill=color)
                d.ellipse((18+x,27+y,78+x,79+y),fill=color)
                for yy in (54,60,66):
                    d.line((8+x,yy+y,33+x,yy+y),fill='black'); d.line((63+x,yy+y,88+x,yy+y),fill='black')
            else:
                d.ellipse((21+x,22+y,75+x,77+y),fill=color)
                d.ellipse((10+x,26+y,29+x,73+y),fill=(55,45,35)); d.ellipse((67+x,26+y,86+x,73+y),fill=(55,45,35))
                d.ellipse((32+x,53+y,64+x,75+y),fill=(220,205,175))
            for ex in (36,60): d.ellipse((ex-3+x,44+y,ex+3+x,50+y),fill='black')
            d.ellipse((44+x,55+y,52+x,61+y),fill='black'); im.save(folder/f'{i:04}.png')
    shutil.copyfile(Path(root)/'Cat/0000.png',Path(root)/'Cat/duplicate.png')
    (Path(root)/'Dog/broken.jpg').write_text('not an image')
if __name__=='__main__': generate()
