"""SSIM identical to skimage.metrics.structural_similarity(data_range=1), loss and metrics."""
import torch
import torch.nn.functional as F


def ssim_sk(p, t, win=7, C1=0.01 ** 2, C2=0.03 ** 2):
    """Per-image SSIM, identical to skimage (7x7 uniform window, sample covariance, valid windows only)."""
    cov = win * win / (win * win - 1)
    mp, mt = F.avg_pool2d(p, win, 1), F.avg_pool2d(t, win, 1)
    vp = cov * (F.avg_pool2d(p * p, win, 1) - mp * mp)
    vt = cov * (F.avg_pool2d(t * t, win, 1) - mt * mt)
    vpt = cov * (F.avg_pool2d(p * t, win, 1) - mp * mt)
    s = ((2 * mp * mt + C1) * (2 * vpt + C2)) / ((mp * mp + mt * mt + C1) * (vp + vt + C2))
    return s.mean(dim=(1, 2, 3))


def criterion(out, gt, clean=None, w_l1=1.0, w_ssim=1.0, w_aux=0.0):
    """L1 + (1 - SSIM) [+ aux L1 of the 128 px clean estimate for arch='two']."""
    pred, aux_pred = out if isinstance(out, tuple) else (out, None)
    p, t = pred.float(), gt.float()
    l1 = F.l1_loss(p, t)
    ss = 1 - ssim_sk(p, t).mean()
    loss = w_l1 * l1 + w_ssim * ss
    parts = {'l1': l1.detach(), 'ssim': ss.detach()}
    if aux_pred is not None and w_aux > 0:
        aux = F.l1_loss(aux_pred.float(), clean.float())
        loss = loss + w_aux * aux
        parts['aux'] = aux.detach()
    return loss, parts


def metrics(pred, gt):
    """Per-image (SSIM, PSNR) on outputs clamped to [0, 1]."""
    p, t = pred.float().clamp(0, 1), gt.float()
    mse = ((p - t) ** 2).mean(dim=(1, 2, 3))
    return ssim_sk(p, t), 10 * torch.log10(1 / mse.clamp(min=1e-12))
