"""Inference-only PyTorch equations for LeWM (official and torch-world variants).
See SOURCES.md for pinned originals. Does not import code from model repositories.
"""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fetch_weights import REG

def images(rgb):
    x=torch.from_numpy(np.ascontiguousarray(rgb)).permute(0,3,1,2).float()/255.
    return (x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]

def read_weights(root,name):
    fn=Path(root)/(name+Path(REG[name][2]).suffix)
    if hashlib.sha256(fn.read_bytes()).hexdigest()!=REG[name][-1]:raise ValueError('weight hash')
    if name=='latent':
        from safetensors.torch import load_file
        return load_file(fn)
    return torch.load(fn,weights_only=True,map_location='cpu')

class WM(nn.Module):
    def __init__(self,root,name):
        super().__init__()
        self.w=read_weights(root,name)
        self.latent=name=='latent'
        self.manual=False
        if self.latent:
            r,c=torch.meshgrid(torch.arange(16),torch.arange(16),indexing='ij')
            def embed(pos):
                a=pos.ravel()[:,None].double()*(1./10000**(torch.arange(48,dtype=torch.float64)/48))
                return torch.cat([a.sin(),a.cos()],dim=1).float()
            self.pos=torch.cat([embed(r),embed(c)],dim=1)[None,:,:]
        self.eval()
    def fc(self,x,k):
        return F.linear(x,self.w[k+'.weight'],self.w.get(k+'.bias'))
    def norm(self,x,k=None,eps=1e-5):
        w=self.w
        if k is None:return F.layer_norm(x,(192,),eps=eps)
        return F.layer_norm(x,(192,),w[k+'.weight'],w[k+'.bias'],eps)
    def head(self,x,k):
        if not self.latent:k+='.net'
        x=self.fc(x,k+'.0')
        w=self.w
        p=k+'.1.'
        x=F.batch_norm(x,w[p+'running_mean'],w[p+'running_var'],w[p+'weight'],w[p+'bias'],training=False)
        return self.fc(F.gelu(x),k+'.3')
    def attend(self,qkv,heads,causal=False):
        b,t=qkv.shape[:2]
        q,k,v=qkv.view(b,t,3,heads,64).permute(2,0,3,1,4).unbind(0)
        if self.manual:
            z=torch.matmul(q,k.transpose(-1,-2))*.125
            if causal:z=z.masked_fill(torch.ones((t,t),dtype=torch.bool).triu(1),float('-inf'))
            y=z.softmax(-1)@v
        else:y=F.scaled_dot_product_attention(q,k,v,is_causal=causal)
        return y.transpose(1,2).reshape(b,t,-1)
    def forward(self,img):
        w=self.w
        world=self.latent
        p='encoder.vit.patch_embed.proj' if world else 'encoder.embeddings.patch_embeddings.projection'
        patches=F.conv2d(img,w[p+'.weight'],w[p+'.bias'],stride=14).flatten(2).transpose(1,2)
        if world:
            x=torch.cat([w['encoder.vit.cls_token'].expand(img.shape[0],-1,-1),patches+self.pos],1)
        else:
            x=torch.cat([w['encoder.embeddings.cls_token'].expand(img.shape[0],-1,-1),patches],1)
            x=x+w['encoder.embeddings.position_embeddings']
        for i in range(12):
            if world:
                p='encoder.vit.transformer.blocks.'+str(i)
                qkv=self.fc(self.norm(x,p+'.norm1',1e-6),p+'.attn.qkv')
                x=x+self.fc(self.attend(qkv,3),p+'.attn.proj')
                z=self.fc(self.norm(x,p+'.norm2',1e-6),p+'.mlp.0')
                x=x+self.fc(F.gelu(z),p+'.mlp.2')
            else:
                p='encoder.encoder.layer.'+str(i)
                h=self.norm(x,p+'.layernorm_before',1e-12)
                qkv=torch.cat([self.fc(h,p+'.attention.attention.'+k) for k in ('query','key','value')],-1)
                x=x+self.fc(self.attend(qkv,3),p+'.attention.output.dense')
                z=self.fc(self.norm(x,p+'.layernorm_after',1e-12),p+'.intermediate.dense')
                x=x+self.fc(F.gelu(z),p+'.output.dense')
        cls=self.norm(x[:,0],'encoder.vit.transformer.norm' if world else 'encoder.layernorm',1e-6 if world else 1e-12)
        return self.head(cls,'projector')
    def predict(self,obs,action):
        assert obs.shape[1:]==(3,192) and action.shape[1:]==(3,10)
        w=self.w
        if self.latent:
            c=self.fc(action,'action_encoder.0')
            c=self.fc(F.silu(self.fc(c,'action_encoder.1.0')),'action_encoder.1.2')
            x=obs+w['pos_embed']
        else:
            c=F.conv1d(action.transpose(1,2),w['action_encoder.patch_embed.weight'],w['action_encoder.patch_embed.bias']).transpose(1,2)
            c=self.fc(F.silu(self.fc(c,'action_encoder.embed.0')),'action_encoder.embed.2')
            x=obs+w['predictor.pos_embedding']
        for i in range(6):
            p=('predictor.blocks.' if self.latent else 'predictor.transformer.layers.')+str(i)
            a,b,g,d,e,f=self.fc(F.silu(c),p+('.modulation.1' if self.latent else '.adaLN_modulation.1')).chunk(6,-1)
            z=self.norm(x,None,1e-6)*(1+b)+a
            if not self.latent:z=self.norm(z,p+'.attn.norm')
            qkv=self.fc(z,p+('.attn.qkv' if self.latent else '.attn.to_qkv'))
            x=x+g*self.fc(self.attend(qkv,16,True),p+('.attn.proj' if self.latent else '.attn.to_out.0'))
            z=self.norm(x,None,1e-6)*(1+e)+d
            if not self.latent:z=self.norm(z,p+'.mlp.net.0')
            z=self.fc(z,p+('.mlp.0' if self.latent else '.mlp.net.1'))
            x=x+f*self.fc(F.gelu(z),p+('.mlp.3' if self.latent else '.mlp.net.4'))
        x=self.norm(x,'predictor.norm' if self.latent else 'predictor.transformer.norm',1e-6 if self.latent else 1e-5)
        return self.head(x[:,-1],'pred_proj')

def encode(model,imgs,batch=8):
    with torch.inference_mode():
        return torch.cat([model(images(imgs[i:i+batch])) for i in range(0,len(imgs),batch)],0)
def forward(model,obs,cmd,batch=128):
    with torch.inference_mode():
        return torch.cat([model.predict(obs[i:i+batch],cmd[i:i+batch]) for i in range(0,len(obs),batch)],0)
