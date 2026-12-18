"""
inspect_model.py - Open models/generator.pt and show what is inside it.

A .pt file is NOT human-readable: torch.save() stores a Python dict
containing tensors (arrays of numbers) in a zipped binary format.
This script loads it and prints its contents in a readable way.

Run:  .venv\Scripts\python inspect_model.py
"""
import torch

ckpt = torch.load("models/generator.pt", map_location="cpu")

# 1) The file is just a Python dictionary with two keys
print("Top-level keys:", list(ckpt.keys()))          # ['state_dict', 'meta']

# 2) 'meta' = the settings used to train this model (so we can rebuild it)
print("\n--- meta (training configuration) ---")
for k, v in ckpt["meta"].items():
    print(f"  {k:12s}: {v}")

# 3) 'state_dict' = every learned weight tensor, by layer name
print("\n--- state_dict (learned weights) ---")
total = 0
for name, tensor in ckpt["state_dict"].items():
    total += tensor.numel()
    print(f"  {name:28s} shape={str(tuple(tensor.shape)):20s} values={tensor.numel()}")
print(f"\nTotal numbers stored: {total:,}  (= ~{total * 4 / 1e6:.1f} MB as 32-bit floats)")

# 4) A peek at actual numbers: the learned embedding vector for class 7 (Sneaker)
print("\nFirst 8 numbers of the label embedding for class 7 (Sneaker):")
print(" ", ckpt["state_dict"]["label_emb.weight"][7][:8])

# 5) Prove it works: rebuild the Generator, load the weights, make one image
from gan.models import Generator
m = ckpt["meta"]
G = Generator(m["z_dim"], m["num_classes"], m["ngf"])
G.load_state_dict(ckpt["state_dict"])
G.eval()
with torch.no_grad():
    img = G(torch.randn(1, m["z_dim"]), torch.tensor([7]))
print("\nGenerated image tensor shape:", tuple(img.shape), "| pixel range:",
      round(img.min().item(), 2), "to", round(img.max().item(), 2))
