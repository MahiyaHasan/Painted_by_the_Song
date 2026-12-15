"""CPU regression tests; no model downloads or human ratings."""
import unittest
from pathlib import Path
from functools import partial
import numpy as np
from PIL import Image
from painted.data import Clip, load_clips
from painted.components import find_components, smooth
from painted.weighting import all_conditions
from painted.mapping import paint
from painted.regions import assign_regions, region_paint
from painted.predictor import MoodPredictor
ROOT=Path(__file__).resolve().parents[1]

class ResearchTests(unittest.TestCase):
    def test_constant_neutral(self):
        clip=Clip('neutral',np.arange(60)*.5,np.zeros(60),np.zeros(60),'SYNTHETIC')
        labels, components, info=find_components(clip)
        self.assertEqual(len(components),1)
        _, weights, _=all_conditions(clip,labels,components,info['v_smooth'],info['a_smooth'])
        for w in weights.values(): np.testing.assert_array_equal(w,[1.])
    def test_even_smoothing(self):
        self.assertEqual(len(smooth(np.arange(7),4)),7)
    def test_short_peak(self):
        clip=Clip('short',np.arange(2)*.5,np.ones(2),np.ones(2),'SYNTHETIC')
        labels, components, info=find_components(clip)
        _,_,extras=all_conditions(clip,labels,components,info['v_smooth'],info['a_smooth'])
        self.assertEqual(extras['peak_window'],(0.,1.))
    def test_gaps_rejected(self):
        clip=Clip('gap',[0,.5,1,2],np.zeros(4),np.zeros(4),'SYNTHETIC')
        with self.assertRaisesRegex(ValueError,'gaps'):find_components(clip)
    def test_zero_weight_no_region(self):
        labels=np.array([[0,0,1,1]])
        owner=assign_regions(labels,np.array([[0.,0.,1.,1.]]),[1.,0.])
        np.testing.assert_array_equal(owner,[0,0])
    def test_insufficient_regions(self):
        labels=np.zeros((5,5),int)
        np.testing.assert_array_equal(assign_regions(labels,np.zeros_like(labels),[.5,.3,.2]),[0])
    def test_reserve_dominant_and_minority(self):
        labels=np.array([[0,1,2]])
        owner=assign_regions(labels,np.array([[0.,.5,1.]]),[.4,.35,.25])
        self.assertEqual(set(owner),{0,1,2});self.assertEqual(owner[2],0)
    def test_real_render_pure_controls(self):
        img=np.array(Image.open(ROOT/'data/images/portrait_astronaut.png').convert('RGB').resize((96,96)))
        colour=partial(paint,texture=False)
        pure=[((-.6,-.4),1.)];zero=pure+[((.6,.4),0.)]
        np.testing.assert_array_equal(colour(img,pure),colour(img,zero))
        out,layout=region_paint(img,zero,painter=colour,return_layout=True)
        np.testing.assert_array_equal(out,colour(img,pure));self.assertEqual(layout['achieved_area'],[1.,0.])
        out,layout=region_paint(img,[((-.6,-.4),.8),((.6,.4),.2)],painter=colour,return_layout=True)
        self.assertEqual(out.shape,img.shape);self.assertAlmostEqual(sum(layout['achieved_area']),1.)
    def test_all_bundled_clips(self):
        for folder,count in [('synthetic',4),('deam_excerpts',22)]:
            clips=load_clips(ROOT/'data'/folder);self.assertEqual(len(clips),count)
            for clip in clips.values():
                labels,components,info=find_components(clip)
                _,weights,_=all_conditions(clip,labels,components,info['v_smooth'],info['a_smooth'])
                self.assertAlmostEqual(sum(c['duration'] for c in components),clip.duration)
                for w in weights.values():self.assertTrue(np.isfinite(w).all() and (w>=0).all() and np.isclose(w.sum(),1))
    def test_grouped_ridge(self):
        rng=np.random.default_rng(0);data={}
        for i in range(3):
            X=rng.normal(size=(12,3))+i
            data[str(i)]={'X':X,'t':np.arange(12)*.5,'v':X[:,0]*.1,'a':X[:,1]*.1}
        model=MoodPredictor(regressor='ridge').fit(data,list(data),alphas=[1.,10.],log=lambda _:None)
        self.assertEqual(len(model.predict_features(data['0']['X'])[0]),12)

if __name__=='__main__':unittest.main()
