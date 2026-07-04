import torch
import torch.nn.functional as F

def mae(output, target):
    with torch.no_grad():
        return F.l1_loss(output, target).item()

def mse(output, target):
    with torch.no_grad():
        return F.mse_loss(output, target).item()

def rmse(output, target):
    with torch.no_grad():
        return torch.sqrt(F.mse_loss(output, target)).item()

def loc_error(output, target):
    with torch.no_grad():
        # Karesel hatanın karekökü üzerinden ortalama mesafe
        return torch.sqrt(F.mse_loss(output, target)).item()

def _get_coords(heatmaps):
    dims = heatmaps.shape
    H, W = dims[-2], dims[-1]
    C = dims[-3]
    
    # Tüm boyutları (Batch, View vs.) tek bir batch-like boyutta düzleştiriyoruz
    heatmaps_flat = heatmaps.reshape(-1, C, H * W)
    max_idx = heatmaps_flat.argmax(dim=2)
    y = torch.div(max_idx, W, rounding_mode='floor')
    x = max_idx % W
    coords = torch.stack([x.float(), y.float()], dim=2)
    
    # Orijinal boyutlara geri döndürüyoruz [..., C, 2]
    return coords.reshape(*dims[:-2], 2)

def pt_error(idx):
    def metric_fn(output, target):
        with torch.no_grad():
            out_coords = _get_coords(output)
            tgt_coords = _get_coords(target)
            # Her nokta için mesafe hesapla, örneğin [..., idx, 2] -> [..., 2]
            dist = torch.norm(out_coords[..., idx, :] - tgt_coords[..., idx, :], dim=-1)
            return dist.mean().item()
    metric_fn.__name__ = f'pt{idx}_err'
    return metric_fn

# 23 nokta için her birine ait metrik fonksiyonlarını ekliyoruz (globals içine kaydolur)
for i in range(23):
    globals()[f'pt{i}_err'] = pt_error(i)

def pck(output, target, threshold=0.05):
    with torch.no_grad():
        # Heaptmap'ler veya normalize koordinatlar üzerinde kaba bir nokta başarı yüzdesi
        distances = torch.abs(output - target)
        inliers = (distances < threshold).float()
        return torch.mean(inliers).item()

def my_metric(output, target):
    with torch.no_grad():
        pred = torch.argmax(output, dim=1)
        assert pred.shape[0] == len(target)
        correct = 0
        correct += torch.sum(pred == target).item()
    return correct / len(target)


def my_metric2(output, target, k=3):
    with torch.no_grad():
        pred = torch.topk(output, k, dim=1)[1]
        assert pred.shape[0] == len(target)
        correct = 0
        for i in range(k):
            correct += torch.sum(pred[:, i] == target).item()
    return correct / len(target)
