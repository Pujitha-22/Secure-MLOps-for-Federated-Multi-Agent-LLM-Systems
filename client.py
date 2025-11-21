import argparse, torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import flwr as fl

transform = transforms.Compose([transforms.ToTensor()])

def get_dataloaders(cid, num_clients=5, batch_size=32):
    # NOTE: download=False because you manually placed the EMNIST files
    ds = datasets.EMNIST(
        root="./data", split="byclass", train=True,
        download=False, transform=transform
    )
    size = len(ds)//num_clients
    splits = [size]*num_clients
    splits[-1] += len(ds) - sum(splits)
    parts = random_split(ds, splits, generator=torch.Generator().manual_seed(42))
    client_ds = parts[cid]
    return DataLoader(client_ds, batch_size=batch_size, shuffle=True), DataLoader(client_ds, batch_size=batch_size)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Flatten(), nn.Linear(28*28,256), nn.ReLU(), nn.Linear(256,62))
    def forward(self,x): return self.f(x)

def maybe_poison(model, enable=False, scale=0.02):
    if not enable: return
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale*torch.sign(torch.randn_like(p)))

class Client(fl.client.NumPyClient):
    def __init__(self, cid, poison=False):
        self.cid = cid
        self.poison = poison
        self.model = Net()
        self.trainloader, self.testloader = get_dataloaders(cid)

    def get_parameters(self, _):
        return [v.detach().cpu().numpy() for v in self.model.state_dict().values()]

    def set_parameters(self, params):
        sd = self.model.state_dict()
        for (k, _), p in zip(sd.items(), params):
            sd
