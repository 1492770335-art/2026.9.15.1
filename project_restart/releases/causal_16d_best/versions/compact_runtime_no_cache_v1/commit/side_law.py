"""Individual and market signals from the released bid/ask move distributions."""
import numpy as np
import torch


def summaries(logits,conditional,risk):
    probs=logits.softmax(-1)
    size=conditional*risk[:,:,None,None,None]
    signed=probs*size
    mean=signed.sum(-1)
    variance=(probs*(size-mean.unsqueeze(-1)).square()).sum(-1)
    def split(field):
        return (field[:,:,0]-field[:,:,1])*.5,(field[:,:,0]+field[:,:,1])*.5
    odds,common_odds=split(probs[...,2]-probs[...,0])
    tail,common_tail=split(signed[...,2]+signed[...,0])
    neutral,common_neutral=split(signed[...,1])
    activity,common_activity=split(1-probs[...,1])
    uncert,common_uncert=split(variance.sqrt())
    return torch.cat((odds,tail,neutral,activity,uncert,common_odds,common_tail,common_neutral,
                      common_activity,common_uncert),dim=-1)


def design(panel,p):
    odd,even=np.split(panel,2,axis=-1)
    direction=np.tanh(p*2)
    relative=even-even.mean(-2,keepdims=True)
    return np.concatenate((odd,*(relative*direction[...,j:j+1] for j in range(3)),
                           odd*np.tanh(even)),axis=-1).astype(np.float32)
