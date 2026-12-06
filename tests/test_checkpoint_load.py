import glob, torch
from pathlib import Path

def test_trained_xlstm_weights_exist_and_load():
    roots = [Path("/home/lee/.hermes-playground/projects/diana_v3_src"),
             Path("/home/lee/.diana_v3"),
             Path("/home/lee/.hermes-playground/kingston-mirror/diana_v3")]
    weights = [p for root in roots for p in root.rglob("*")
               if p.suffix in (".pt", ".pth") and "xlstm" in p.name.lower()]
    assert weights, "no trained xLSTM weights file found on any known root"
    state = torch.load(weights[0], map_location="cpu", weights_only=True)
    assert isinstance(state, dict) and len(state) > 0
