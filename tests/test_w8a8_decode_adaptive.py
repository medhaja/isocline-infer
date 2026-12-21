import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from isocline_infer.models.w8a8_decode_adaptive import normalize_width_plan,activate_width_plan,check_width_calls
from benchmarks.run_linux_w8a8_decode_adaptive import select_plan


def state_for(mask,b):
    return dict(mode="selective",layers={str(i):{
        f"{k}:{b}":1 for k,ids in mask.items() if i in ids and (k=="down" or b in (1,4))
    } for i in range(24)})


def proof():
    masks={"a":dict(gate_up=[0],down=[0,1]),"b":dict(gate_up=[0],down=[1])}
    q=dict(frozen_masks=masks,results={},nll={},timings={})
    for b in (1,4,16,32):
        k=str(b)
        q["results"][k]={}
        q["nll"][k]={"off":dict(tokens=992,nll=2.)}
        def trial():
            return {"reference_before":dict(median_decode_step_ms=10.),
                    "reference_after":dict(median_decode_step_ms=10.)}
        q["timings"][k]=[trial(),trial()]
        for name,mask in masks.items():
            a=dict(native=state_for(mask,b))
            q["results"][k][name]=dict(passed=True,checkpoints=1024,max_relative_rmse=.1,min_cosine=.995,
                    top1_mismatches=0,candidate_activation=a)
            q["nll"][k][name]=dict(tokens=992,nll=2.01,activation=a)
            for t in q["timings"][k]:
                t[name]=dict(median_decode_step_ms=8. if name=="a" else 9.,activation=a)
    return q


class Policy(unittest.TestCase):
    def test_effective_plan(self):
        p=normalize_width_plan({32:dict(gate_up=[0],down=[3,2])})
        self.assertEqual(p,{32:dict(gate_up=[],down=[2,3])})
        for b in (True,"1",2,8,64):
            with self.assertRaises(ValueError):
                normalize_width_plan({b:dict(gate_up=[],down=[])})
        with self.assertRaises(ValueError):
            normalize_width_plan({1:dict(gate_up=[],down=[24])})

    def test_install_and_clear(self):
        layers=[NS(mlp=NS(w8a8_gate_up=NS(w8a8_decode_cache=NS()),
                           down_proj=NS(w8a8_decode_cache=NS()))) for _ in range(24)]
        model=NS(model=NS(layers=layers))
        mod=NS(activate=lambda m,mode:setattr(m,"w8a8_decode_mode",mode))
        with patch.dict(sys.modules,{"isocline_infer.models.w8a8_decode_model":mod}):
            activate_width_plan(model,{1:dict(gate_up=[0],down=[1]),32:dict(gate_up=[0],down=[0,1])})
            g=layers[0].mlp.w8a8_gate_up.w8a8_decode_cache
            d=layers[1].mlp.down_proj.w8a8_decode_cache
            self.assertEqual(g.selected_widths,{1})
            self.assertEqual(d.selected_widths,{1,32})
            self.assertEqual(layers[0].mlp.down_proj.w8a8_decode_cache.selected_widths,{32})
            activate_width_plan(model,{})
            self.assertEqual(d.mode,"off")
            self.assertFalse(d.selected_widths)

    def test_mixed_calls(self):
        p={1:dict(gate_up=[0],down=[1]),32:dict(gate_up=[],down=[0,1])}
        s=dict(mode="width_adaptive",layers={str(i):{} for i in range(24)})
        s["layers"]["0"].update({"gate_up:1":1,"down:32":1})
        s["layers"]["1"].update({"down:1":1,"down:32":2})
        self.assertTrue(check_width_calls(s,p,(1,32,2,8)))
        s["layers"]["1"]["down:8"]=1
        self.assertFalse(check_width_calls(s,p,(1,32,2,8)))

    def test_select_and_recompute_threshold(self):
        q=proof()
        q["results"]["32"]["a"]["min_cosine"]=.989
        q["timings"]["16"][0]["a"]["median_decode_step_ms"]=10/1.0199
        p,s=select_plan(q)
        self.assertEqual([s[b]["name"] for b in (1,4,16,32)],["a","a","b","b"])
        self.assertEqual(p[32]["gate_up"],[])
        q["nll"]["16"]["b"]["nll"]=2.2
        with self.assertRaises(ValueError):
            select_plan(q)

    def test_reject_unproven_activation(self):
        q=proof()
        q["results"]["1"]["a"]["candidate_activation"]["native"]["layers"]["1"].clear()
        _,s=select_plan(q)
        self.assertEqual(s[1]["name"],"b")


if __name__=="__main__":
    unittest.main()
