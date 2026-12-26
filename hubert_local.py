import torch
from pathlib import Path
from transformers import HubertModel, HubertConfig

def load_hubert(folder):
    weights=torch.load(Path(folder)/"pytorch_model.bin", map_location="cpu", weights_only=True)
    # Legacy checkpoints use weight_g and weight_v for the positional convolution.
    prefix="encoder.pos_conv_embed.conv."
    for i,suffix in enumerate(("weight_g","weight_v")):
        weights[prefix+"parametrizations.weight.original"+str(i)]=weights.pop(prefix+suffix)
    for key in ("final_proj.weight","final_proj.bias"):
        weights.pop(key,None)
    model=HubertModel(HubertConfig.from_pretrained(folder,local_files_only=True))
    model.load_state_dict(weights,strict=True)
    return model.eval()
