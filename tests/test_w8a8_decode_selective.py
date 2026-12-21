import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from isocline_infer.models.w8a8_decode_selective import normalize,rank_layers,activate_plan,check_calls
from benchmarks.run_linux_w8a8_decode_selective import SCHEDULE,MIXED_WIDTHS,choose_candidates,quality_gate


class Policy(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize({"gate_up":[7,0],"down":[3,2]}),{"gate_up":[0,7],"down":[2,3]})
        for ids in ([24],[-1],[True],[1,1]):
            with self.assertRaises(ValueError):
                normalize({"gate_up":[],"down":ids})

    def test_worst_width_rank(self):
        scores={b:{i:dict(mean_squared_relative_rmse=.04,max_relative_rmse=.2) for i in range(24)} for b in (16,32)}
        for b in (16,32):
            scores[b][7]=dict(mean_squared_relative_rmse=.001,max_relative_rmse=.01)
        scores[16][3]=dict(mean_squared_relative_rmse=0,max_relative_rmse=0)
        self.assertEqual(rank_layers(scores)[0],7)
        scores[32][7]["max_relative_rmse"]=math.nan
        self.assertRaises(ValueError,rank_layers,scores)

    def test_shape_schedule_and_accounting(self):
        self.assertEqual(len(SCHEDULE),31)
        self.assertEqual(set(SCHEDULE),set(MIXED_WIDTHS))
        self.assertTrue(all(32%m==0 for m in SCHEDULE))
        plan={"gate_up":[0],"down":[0,7]}
        state={"mode":"selective","layers":{str(i):{} for i in range(24)}}
        state["layers"]["0"].update({"gate_up:1":1,"gate_up:4":2})
        for i in (0,7):
            state["layers"][str(i)].update({f"down:{m}":1 for m in (1,4,16,32)})
        self.assertTrue(check_calls(state,plan,MIXED_WIDTHS))
        state["layers"]["7"]["down:8"]=1
        self.assertFalse(check_calls(state,plan,MIXED_WIDTHS))

    def test_freeze_and_exact_fallback(self):
        profiles=[dict(budget=n,passed=p) for n,p in ((0,True),(4,True),(8,True),(12,True),(16,False))]
        self.assertEqual([p["budget"] for p in choose_candidates(profiles)],[12,8])
        plan={"gate_up":list(range(24)),"down":[]}
        r=dict(checkpoints=1024,exact_logit_rows=1024,max_abs_error=0,top1_mismatches=0,
               max_relative_rmse=0,min_cosine=1.)
        self.assertTrue(quality_gate(r,1024,plan,(32,)))
        r.update(exact_logit_rows=1000,max_abs_error=.01)
        self.assertFalse(quality_gate(r,1024,plan,(32,)))
        self.assertTrue(quality_gate(r,1024,plan,(4,)))

    def test_static_plan_activation(self):
        import sys
        mod=SimpleNamespace(activate=lambda m,mode:setattr(m,"w8a8_decode_mode",mode))
        layers=[SimpleNamespace(mlp=SimpleNamespace(
            w8a8_gate_up=SimpleNamespace(w8a8_decode_cache=SimpleNamespace()),
            down_proj=SimpleNamespace(w8a8_decode_cache=SimpleNamespace()))) for _ in range(24)]
        model=SimpleNamespace(model=SimpleNamespace(layers=layers))
        with patch.dict(sys.modules,{"isocline_infer.models.w8a8_decode_model":mod}):
            activate_plan(model,{"gate_up":[0,1],"down":[1,2]})
        self.assertEqual(model.w8a8_decode_mode,"selective")
        self.assertEqual([l.mlp.w8a8_gate_up.w8a8_decode_cache.mode for l in layers[:3]],["gate","gate","off"])
        self.assertEqual([l.mlp.down_proj.w8a8_decode_cache.mode for l in layers[:3]],["off","down","down"])


if __name__=="__main__":
    unittest.main()
