import os
from pathlib import Path
import math
import torch
import yaml

os.chdir(Path(__file__).resolve().parents[2])

p = Path("docs/race/fixtures/gradient_visibility_v1.yaml")
data = yaml.safe_load(p.read_text())

def tensor(value, grad=False):
    def normalize(item):
        if isinstance(item, list):
            return [normalize(x) for x in item]
        return float(item)
    return torch.tensor(normalize(value), dtype=torch.float64, requires_grad=grad)

for case in data["cases"]:
    mask = torch.tensor(case["validity"], dtype=torch.bool)[None, :, None]
    raw = [tensor(case["inputs"][name], True)
           for name in ("query_assignments", "key_assignments", "value")]
    q, k, v = [torch.where(mask, x, 0.) for x in raw]
    g = torch.where(mask, tensor(case["inputs"]["output_adjoints"]), 0.)
    a = k.cumsum(dim=1)
    u = (k[..., None] * v[:, :, None, :]).cumsum(dim=1)
    for mode in ("PaperRatio", "RepoBucketMean"):
        if mode == "PaperRatio":
            d = (q*a).sum(-1, keepdim=True)
            ok = mask & (d > 0)
            y = torch.where(ok, (q[..., None]*u).sum(-2) / torch.where(ok,d,1.), 0.)
        else:
            y = torch.where(mask, (q[...,None]*u/(a[...,None]+float(data["epsilon"]))).sum(-2), 0.)
        expected = case["expected"][mode]
        for x, key in [(y,"context"),(a[:,-1],"final_mass"),(u[:,-1],"final_weighted_values")]:
            torch.testing.assert_close(x, tensor(expected[key]), atol=1e-9, rtol=1e-9)
        for gradient, key in zip(torch.autograd.grad((y*g).sum(),raw,retain_graph=True),
                                 ("d_query_assignments","d_key_assignments","d_value"),strict=True):
            torch.testing.assert_close(gradient,tensor(expected[key]),atol=1e-9,rtol=1e-9)
    print(case["id"], "both modes matched CPU f64 autograd")
