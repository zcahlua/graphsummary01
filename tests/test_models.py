"""神经模块的 CPU 单元测试。无需 GPU，不含 optimizer 步骤。"""
import unittest
import torch
from gs.models import MODELS, SummaryModel, count_parameters, query_features


class ModelTests(unittest.TestCase):
    def test_messages(self):
        torch.manual_seed(78)
        p = torch.rand(5,1,33)
        p = (p/p.sum(-1, keepdim=True)).expand(-1,3,-1)
        q = query_features(torch.tensor([[1,2],[2,1],[4,5],[5,5],[1,1]]),"P3",16)
        counts = {}
        for mode in MODELS:
            for w in (1,4):
                model = SummaryModel("P3",16,mode,w,64)
                z = model.encode(p)
                self.assertEqual(tuple(z.shape),(5,3,33 if mode=="full" else w))
                self.assertTrue(torch.isfinite(model(p,q)).all())
                self.assertTrue(torch.allclose(model(p,q),model.decode(z,q)))
                self.assertTrue(torch.allclose(z,model.encode(p.flip(-1)),atol=1e-5))
                if mode not in ("independent","role"):
                    self.assertTrue(torch.allclose(z[:,0],z[:,1]))
                if mode == "role":
                    self.assertTrue(torch.allclose(z[:,1],z[:,2]))
                model(p,q).sum().backward()
                self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all()
                                    for t in model.parameters()))
                counts[mode,w] = count_parameters(model)
        for w in (1,4):
            self.assertLess(abs(counts["matched_shared",w]/counts["independent",w]-1),.02)


if __name__ == "__main__":
    unittest.main()
