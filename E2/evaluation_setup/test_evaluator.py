import unittest
import numpy as np
import evaluate_e2 as e

class EvaluationTests(unittest.TestCase):
    def test_duplicate_detection_only_one_true_positive(self):
        gt=np.array([[0,0,10,10]],dtype=float)
        pred=np.array([[0,0,10,10],[0,0,10,10],[30,30,40,40]],dtype=float)
        result=e.match_predictions(pred,gt)
        self.assertEqual(result.sum(axis=0).tolist(),[1]*10)
        self.assertTrue(result[0].all())
        self.assertFalse(result[1:].any())
    def test_empty_predictions_and_labels(self):
        self.assertEqual(e.match_predictions(np.empty((0,4)),np.ones((1,4))).shape,(0,10))
        self.assertFalse(e.match_predictions(np.ones((2,4)),np.empty((0,4))).any())
    def test_restore_and_clip(self):
        pred=np.array([[0,0,640,640],[160,240,480,400]],dtype=float)
        result=e.native_boxes(pred,(320,640),((1.,1.),(0,160)))
        np.testing.assert_allclose(result,[[0,0,640,320],[160,80,480,240]])
    def test_freeze_selects_validation_not_latest(self):
        rows=[{'epoch':10,'metrics':{'mAP50_95':.7,'mAP50':.9}}, {'epoch':60,'metrics':{'mAP50_95':.6,'mAP50':.95}}]
        self.assertEqual(e.select_best(rows)['epoch'],10)

if __name__=='__main__': unittest.main()
