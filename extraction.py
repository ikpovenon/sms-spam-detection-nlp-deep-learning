"""Encodage partagé entre le notebook et l'application."""
import torch

def extraire_embeddings(textes, model, tokenizer, device, batch_size=16):
    """Moyenne de la dernière couche, tokens spéciaux inclus, padding exclu."""
    lots = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(textes), batch_size):
            lot = list(textes.iloc[i:i+batch_size] if hasattr(textes, 'iloc') else textes[i:i+batch_size])
            entrees = tokenizer(lot, padding=True, truncation=True, max_length=512,
                                return_tensors="pt").to(device)
            h = model(**entrees).last_hidden_state
            masque = entrees["attention_mask"].unsqueeze(-1)
            lots.append(((h * masque).sum(1) / masque.sum(1).clamp(min=1)).cpu())
    return torch.cat(lots).numpy()
