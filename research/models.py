"""Private sensor encoders communicating only through categorical symbols."""

import torch
from torch import nn
from torch.nn import functional as F


class SensorAgent(nn.Module):
    def __init__(self,vocabulary,length):
        super().__init__()
        self.vocabulary,self.length = vocabulary,length
        self.temporal = nn.Sequential(
            nn.AvgPool1d(4,4), nn.Conv1d(3,24,5,2,2), nn.GELU(),
            nn.Conv1d(24,32,5,2,2), nn.GELU(), nn.Conv1d(32,32,3,padding=1),
            nn.GELU(), nn.AdaptiveAvgPool1d(4), nn.Flatten(),
        )
        self.encoder = nn.Sequential(nn.Linear(140,64),nn.LayerNorm(64),nn.GELU())
        self.policy = nn.Linear(64,length*vocabulary)
        self.incoming = nn.Sequential(nn.Linear(length*vocabulary,64),nn.LayerNorm(64),nn.GELU())
        self.compatibility = nn.Sequential(nn.Linear(64*3,64),nn.GELU(),nn.Linear(64,1))

    def encode(self,x):
        shape = x.shape[:-2]
        values = x.reshape(-1,3,128)
        centered = values-values.mean(-1,keepdim=True)
        stats = torch.cat((values.mean(-1),centered.square().mean(-1).add(1e-6).sqrt(),
                           (values[...,1:]-values[...,:-1]).abs().mean(-1),values.abs().amax(-1)),dim=-1)
        return self.encoder(torch.cat((self.temporal(values),stats),dim=-1)).reshape(*shape,64)

    def emit(self, features, tau=1.0):
        logits = self.policy(features).reshape(-1,self.length,self.vocabulary)
        if self.training:
            uniform = torch.rand_like(logits).clamp(1e-6,1-1e-6)
            noise = -(-uniform.log()).log()
            soft = ((logits+noise)/tau).softmax(-1)
            token_ids = soft.argmax(-1)
            hard = F.one_hot(token_ids,self.vocabulary).to(logits.dtype)
            # The parenthesized difference is exactly zero in the forward pass.
            return hard+(soft-soft.detach()),token_ids
        ids = logits.argmax(-1)
        return F.one_hot(ids,self.vocabulary).to(logits.dtype),ids

    def choose(self,candidates,message):
        if message is None:
            projected = torch.zeros_like(candidates)
        else:
            projected = self.incoming(message.flatten(1)).unsqueeze(1).expand_as(candidates)
        return self.compatibility(torch.cat((candidates,projected,candidates*projected),dim=-1)).squeeze(-1)


class Team(nn.ModuleList):
    def __init__(self,vocabulary,length):
        super().__init__([SensorAgent(vocabulary,length),SensorAgent(vocabulary,length)])
        assert not {p.data_ptr() for p in self[0].parameters()} & {p.data_ptr() for p in self[1].parameters()}

    def scores(self,sensor_target,sensor_candidates,direction,tau,enabled=True):
        sender,receiver = self[direction],self[1-direction]
        message = sender.emit(sender.encode(sensor_target),tau)[0] if enabled else None
        return receiver.choose(receiver.encode(sensor_candidates),message)
