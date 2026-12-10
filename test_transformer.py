
import torch

from models.transformer import TransformerEncoderModel

# Instancia o modelo
model = TransformerEncoderModel()

# Simula um lote de 64 curvas de luz
x = torch.randn(64, 1, 2001)

# Executa o modelo
with torch.no_grad():
    output = model(x)

print("Entrada:", x.shape)
print("Saída:", output.shape)

# Quantidade de parâmetros treináveis
parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Parâmetros treináveis:", parameters)

# Verifica a saída
assert output.shape == (64,)

print("TESTE DO TRANSFORMER: OK")
