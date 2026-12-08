import unittest,tempfile
from pathlib import Path
import numpy as np
import keras
from pipeline import curate,split_rows,load_image,ImageBatches,predict_image,build_model
from make_demo import generate

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.root=Path(cls.tmp.name); generate(cls.root,20)
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def test_cleaning(self):
        rows,log=curate(self.root); self.assertEqual(len(rows),40); self.assertEqual(log['invalid'],1); self.assertEqual(log['duplicates'],1)
    def test_missing_folder(self):
        with self.assertRaises(ValueError): curate(self.root/'missing')
    def test_splits(self):
        rows,_=curate(self.root); parts=split_rows(rows); sets=[{p for p,_ in part} for part in parts]
        self.assertEqual(sum(map(len,sets)),40); self.assertEqual(len(set.union(*sets)),40)
        for part in parts: self.assertEqual({y for _,y in part},{0,1})
    def test_invalid_image(self):
        with self.assertRaises(OSError): load_image(self.root/'Dog/broken.jpg')
    def test_batch(self):
        rows,_=curate(self.root); x,y=ImageBatches(rows,8)[0]; self.assertEqual(x.shape,(8,64,64,3)); self.assertEqual(y.shape,(8,1)); self.assertTrue(np.isfinite(x).all())
    def test_model_output(self):
        model=build_model(); result=predict_image(model,self.root/'Cat/0000.png'); self.assertIn(result['label'],['Cat','Dog']); self.assertAlmostEqual(result['cat_score']+result['dog_score'],1.)
    def test_saved_model(self):
        model=keras.models.load_model('outputs/demo/cats_dogs.keras',compile=False); result=predict_image(model,self.root/'Dog/0000.png'); self.assertIn(result['label'],['Cat','Dog'])
