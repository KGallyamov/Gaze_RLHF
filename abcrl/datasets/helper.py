import torch


def collator(data):
    return dict((key, [d[key] for d in data]) for key in data[0])
#     return dict((key, torch.stack([d[key] for d in data])) for key in data[0] if key == 'input_ids')
