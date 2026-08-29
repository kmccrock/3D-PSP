"""
Stage 7: Feature extraction from 32-channel surface images.

Adapted from extract_features_v6.py — hardcoded Proton Drive paths replaced
with argparse. Extracts 11 texture/spatial feature families per channel plus
cross-channel co-localisation features.

Usage:
    python 07_extract_features.py \
        --input_path  /data/output/multichannel_dataset_manipulated.npz \
        --output_path /data/output/protein_features.npz \
        [--Ng 16] [--threshold_sd 1.0]
"""
import argparse
import sys
import warnings
import os
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import pdist

warnings.filterwarnings("ignore")


# ── Feature functions (identical to extract_features_v6.py) ──────────────────

def quantize_image(img, mask, Ng=16):
    out = np.full(img.shape, -1, dtype=int)
    vals = img[mask]
    if vals.size == 0:
        return out
    vmin, vmax = vals.min(), vals.max()
    if vmax == vmin:
        out[mask] = 0
    else:
        out[mask] = np.clip(
            ((vals - vmin) / (vmax - vmin) * (Ng - 1)).astype(int), 0, Ng - 1
        )
    return out


def compute_basic_stats(img, mask):
    vals = img[mask]
    if vals.size == 0:
        return np.zeros(5), ["mean", "std", "p5", "p50", "p95"]
    feats = np.array([vals.mean(), vals.std(),
                      np.percentile(vals, 5), np.percentile(vals, 50), np.percentile(vals, 95)])
    return feats, ["mean", "std", "p5", "p50", "p95"]


def compute_fos(img, mask):
    vals = img[mask]
    if vals.size < 2:
        return np.zeros(9), _fos_names()
    mean = vals.mean(); std = vals.std()
    hist, edges = np.histogram(vals, bins=64)
    mode_bin = np.argmax(hist)
    mode = (edges[mode_bin] + edges[mode_bin + 1]) / 2
    skewness = np.mean(((vals - mean) / (std + 1e-12)) ** 3)
    kurtosis = np.mean(((vals - mean) / (std + 1e-12)) ** 4)
    p = hist / hist.sum(); p = p[p > 0]
    entropy = -np.sum(p * np.log2(p))
    vmin, vmax = vals.min(), vals.max()
    rms = np.sqrt(np.mean(vals ** 2))
    cv = (std / abs(mean)) if abs(mean) > 1e-12 else 0.0
    p_full = hist / hist.sum()
    hist_uniformity = np.sum(p_full ** 2)
    feats = np.array([mode, skewness, kurtosis, entropy, vmin, vmax, rms, cv, hist_uniformity])
    return feats, _fos_names()


def _fos_names():
    return ["fos_mode","fos_skew","fos_kurt","fos_entropy","fos_min","fos_max","fos_rms","fos_cv","fos_hist_uniformity"]


def compute_glszm(img, mask, Ng=16):
    qimg = quantize_image(img, mask, Ng)
    valid_mask = (qimg >= 0)
    if valid_mask.sum() == 0:
        return np.zeros(13), _glszm_names()
    max_zone = 0; zones = []
    for g in range(Ng):
        binary = (qimg == g).astype(int)
        if binary.sum() == 0: continue
        labeled, num_features = ndimage.label(binary)
        for zone_id in range(1, num_features + 1):
            size = (labeled == zone_id).sum()
            zones.append((g, size))
            if size > max_zone: max_zone = size
    if not zones:
        return np.zeros(13), _glszm_names()
    S = np.zeros((Ng, max_zone), dtype=float)
    for g, s in zones: S[g, s - 1] += 1
    Nz = S.sum(); Np = valid_mask.sum()
    i_arr = np.arange(1, Ng + 1).reshape(-1, 1)
    j_arr = np.arange(1, max_zone + 1).reshape(1, -1)
    SZE   = np.sum(S / (j_arr ** 2)) / Nz
    LZE   = np.sum(S * (j_arr ** 2)) / Nz
    GLN   = np.sum(np.sum(S, axis=1) ** 2) / Nz
    ZSN   = np.sum(np.sum(S, axis=0) ** 2) / Nz
    ZP    = Nz / Np
    LGZE  = np.sum(S / (i_arr ** 2)) / Nz
    HGZE  = np.sum(S * (i_arr ** 2)) / Nz
    SZLGE = np.sum(S / (i_arr ** 2 * j_arr ** 2)) / Nz
    SZHGE = np.sum(S * i_arr ** 2 / j_arr ** 2) / Nz
    LZLGE = np.sum(S * j_arr ** 2 / i_arr ** 2) / Nz
    LZHGE = np.sum(S * i_arr ** 2 * j_arr ** 2) / Nz
    p_ij  = S / Nz
    mu_i  = np.sum(i_arr * p_ij); mu_j = np.sum(j_arr * p_ij)
    GLV   = np.sum(p_ij * (i_arr - mu_i) ** 2)
    ZSV   = np.sum(p_ij * (j_arr - mu_j) ** 2)
    feats = np.array([SZE,LZE,GLN,ZSN,ZP,LGZE,HGZE,SZLGE,SZHGE,LZLGE,LZHGE,GLV,ZSV])
    return feats, _glszm_names()


def _glszm_names():
    return ["glszm_SZE","glszm_LZE","glszm_GLN","glszm_ZSN","glszm_ZP",
            "glszm_LGZE","glszm_HGZE","glszm_SZLGE","glszm_SZHGE","glszm_LZLGE","glszm_LZHGE","glszm_GLV","glszm_ZSV"]


def compute_ngtdm(img, mask, Ng=16, d=1):
    qimg = quantize_image(img, mask, Ng)
    kernel_size = 2*d + 1; kernel = np.ones((kernel_size, kernel_size)); kernel[d, d] = 0
    n_neighbors = kernel.sum()
    float_img = qimg.astype(float); float_img[qimg < 0] = 0
    valid = (qimg >= 0).astype(float)
    neighbor_sum   = ndimage.convolve(float_img, kernel, mode='constant', cval=0)
    neighbor_count = ndimage.convolve(valid,     kernel, mode='constant', cval=0)
    full_neighborhood = (neighbor_count >= n_neighbors) & (qimg >= 0)
    if full_neighborhood.sum() == 0:
        return np.zeros(5), _ngtdm_names()
    avg_neighbor = np.zeros_like(float_img)
    avg_neighbor[full_neighborhood] = neighbor_sum[full_neighborhood] / neighbor_count[full_neighborhood]
    s = np.zeros(Ng); n = np.zeros(Ng)
    for g in range(Ng):
        pix_mask = full_neighborhood & (qimg == g)
        n[g] = pix_mask.sum()
        if n[g] > 0: s[g] = np.sum(np.abs(g - avg_neighbor[pix_mask]))
    Nvp = full_neighborhood.sum(); p = n / Nvp; eps = 1e-12
    coarseness = 1.0 / (np.sum(p * s) + eps)
    active = np.where(n > 0)[0]; Ngp = len(active)
    contrast = busyness = complexity = strength = 0.0
    if Ngp > 1:
        sum_pipj = sum(p[active[ii]]*p[active[jj]]*(active[ii]-active[jj])**2
                       for ii in range(Ngp) for jj in range(ii+1, Ngp))
        contrast = (1.0/(Ngp*(Ngp-1))*2*sum_pipj) * (s.sum()/Nvp)
        num = np.sum(p*s)
        denom = sum(abs(active[ii]*p[active[ii]] - active[jj]*p[active[jj]])
                    for ii in range(Ngp) for jj in range(Ngp) if ii != jj)
        busyness = num / (denom + eps)
        complexity = sum((abs(active[ii]-active[jj])/(Nvp*(p[active[ii]]+p[active[jj]])+eps)) *
                         (p[active[ii]]*s[active[ii]] + p[active[jj]]*s[active[jj]])
                         for ii in range(Ngp) for jj in range(Ngp) if ii != jj)
        num2 = sum((p[active[ii]]+p[active[jj]])*(active[ii]-active[jj])**2
                   for ii in range(Ngp) for jj in range(Ngp) if ii != jj)
        strength = num2 / (s.sum() + eps)
    return np.array([coarseness, contrast, busyness, complexity, strength]), _ngtdm_names()


def _ngtdm_names():
    return ["ngtdm_coarseness","ngtdm_contrast","ngtdm_busyness","ngtdm_complexity","ngtdm_strength"]


def compute_patch_features(img, mask, threshold_sd=1.0):
    vals = img[mask]
    if vals.size < 2: return np.zeros(10), _patch_names()
    mu = vals.mean(); sd = vals.std()
    if sd < 1e-12: return np.zeros(10), _patch_names()
    n_valid = mask.sum(); results = []
    for sign in [1, -1]:
        thresh_mask = mask & (img > mu + threshold_sd*sd if sign==1 else img < mu - threshold_sd*sd)
        labeled, n_patches = ndimage.label(thresh_mask)
        if n_patches == 0: results.extend([0,0,0,0,0]); continue
        sizes = ndimage.sum(thresh_mask, labeled, range(1, n_patches+1))
        largest_id = np.argmax(sizes) + 1
        results.extend([
            n_patches,
            sizes.max() / n_valid,
            np.mean(img[labeled == largest_id]),
            thresh_mask.sum() / n_valid,
            np.mean(img[thresh_mask]),
        ])
    return np.array(results), _patch_names()


def _patch_names():
    out = []
    for p in ["pos","neg"]:
        out += [f"patch_{p}_n_patches",f"patch_{p}_largest_area_frac",
                f"patch_{p}_largest_mean_intensity",f"patch_{p}_total_area_frac",f"patch_{p}_mean_intensity"]
    return out


def compute_spatial_concentration(img, mask):
    vals = img[mask]
    if vals.size < 2: return np.zeros(3), _conc_names()
    absvals = np.sort(np.abs(vals)); n = len(absvals); total = absvals.sum()
    if total < 1e-12: return np.zeros(3), _conc_names()
    cumsum = np.cumsum(absvals)
    gini = 1 - 2*cumsum.sum()/(n*total) + 1/n
    top10_frac = absvals[int(np.ceil(n*0.9)):].sum() / total
    top25_frac = absvals[int(np.ceil(n*0.75)):].sum() / total
    return np.array([gini, top10_frac, top25_frac]), _conc_names()


def _conc_names():
    return ["conc_gini","conc_top10_frac","conc_top25_frac"]


def compute_moran_i(img, mask):
    def _moran(arr, m):
        v = arr[m]
        if v.size < 5: return 0.0
        mean_v = v.mean(); dev = arr - mean_v; dev[~m] = 0
        n = m.sum(); numerator = W = 0.0
        for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
            sh = np.roll(np.roll(dev,-dy,0),-dx,1)
            sm = np.roll(np.roll(m,-dy,0),-dx,1)
            bv = m & sm
            numerator += np.sum(dev[bv]*sh[bv]); W += bv.sum()
        denom = np.sum(dev[m]**2)
        if denom < 1e-12 or W < 1: return 0.0
        return (n/W)*(numerator/denom)
    moran_all = _moran(img, mask)
    vals = img[mask]; mu = vals.mean() if vals.size > 0 else 0.0
    pos_mask = mask & (img > mu); neg_mask = mask & (img < mu)
    moran_pos = _moran(img, pos_mask) if pos_mask.sum() > 5 else 0.0
    moran_neg = _moran(img, neg_mask) if neg_mask.sum() > 5 else 0.0
    return np.array([moran_all, moran_pos, moran_neg]), ["moran_I_all","moran_I_pos","moran_I_neg"]


def compute_gradient_features(img, mask):
    work = img.copy().astype(float); work[~mask] = np.nan
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); gy, gx = np.gradient(work)
    mag = np.sqrt(gx**2 + gy**2)
    eroded = ndimage.binary_erosion(mask, iterations=1)
    valid_grad = eroded & np.isfinite(mag)
    if valid_grad.sum() == 0: return np.zeros(3), ["grad_mean","grad_std","grad_max"]
    g = mag[valid_grad]
    return np.array([g.mean(), g.std(), g.max()]), ["grad_mean","grad_std","grad_max"]


def compute_centroid_dispersion(img, mask, threshold_sd=1.0):
    vals = img[mask]
    if vals.size < 2: return np.zeros(10), _centroid_names()
    mu = vals.mean(); sd = vals.std()
    if sd < 1e-12: return np.zeros(10), _centroid_names()
    rows, cols = np.indices(img.shape); results = []
    global_centroids = {}; global_weights = {}
    for sign in [1, -1]:
        label = "pos" if sign==1 else "neg"
        thresh_mask = mask & (img > mu+threshold_sd*sd if sign==1 else img < mu-threshold_sd*sd)
        labeled, n_patches = ndimage.label(thresh_mask)
        if n_patches < 1:
            results.extend([0,0,0,0]); global_centroids[label]=None; global_weights[label]=0.0; continue
        centroids=[]; weights=[]
        for pid in range(1, n_patches+1):
            pmask = labeled==pid; intensity = np.abs(img[pmask]); w = intensity.sum()
            if w > 0: cr=np.average(rows[pmask],weights=intensity); cc=np.average(cols[pmask],weights=intensity)
            else:     cr=rows[pmask].mean(); cc=cols[pmask].mean()
            centroids.append((cr,cc)); weights.append(w)
        centroids=np.array(centroids); weights=np.array(weights)
        if weights.sum()>0: w_cr=np.average(centroids[:,0],weights=weights); w_cc=np.average(centroids[:,1],weights=weights)
        else: w_cr=centroids[:,0].mean(); w_cc=centroids[:,1].mean()
        global_centroids[label]=np.array([w_cr,w_cc]); global_weights[label]=weights.sum()
        mean_pairwise = pdist(centroids).mean() if n_patches >= 2 else 0.0
        centroid_std  = np.sqrt(centroids[:,0].var()+centroids[:,1].var())
        results.extend([mean_pairwise, centroid_std, w_cr, w_cc])
    if global_centroids["pos"] is not None and global_centroids["neg"] is not None:
        dipole_dist = np.linalg.norm(global_centroids["pos"]-global_centroids["neg"])
        dipole_moment = dipole_dist*(global_weights["pos"]+global_weights["neg"])
    else:
        dipole_dist = dipole_moment = 0.0
    results.extend([dipole_dist, dipole_moment])
    return np.array(results), _centroid_names()


def _centroid_names():
    out=[]
    for p in ["pos","neg"]:
        out+=[f"centroid_{p}_mean_pairwise_dist",f"centroid_{p}_dispersion",
              f"centroid_{p}_weighted_r",f"centroid_{p}_weighted_c"]
    return out+["centroid_dipole_dist","centroid_dipole_moment"]


def compute_glcm(img, mask, Ng=16, distances=None):
    if distances is None: distances=[1]
    qimg  = quantize_image(img, mask, Ng); valid = (qimg >= 0)
    if valid.sum() < 2: return np.zeros(4*len(distances)), _glcm_names(distances)
    offsets = [(0,1),(1,0),(1,1),(1,-1)]; all_feats=[]
    for d in distances:
        P = np.zeros((Ng,Ng), dtype=float)
        for dy,dx in offsets:
            dy_d,dx_d = dy*d,dx*d
            rows_v=range(max(0,-dy_d), min(img.shape[0],img.shape[0]-dy_d))
            cols_v=range(max(0,-dx_d), min(img.shape[1],img.shape[1]-dx_d))
            for r in rows_v:
                for c_ in cols_v:
                    if valid[r,c_] and valid[r+dy_d,c_+dx_d]:
                        P[qimg[r,c_],qimg[r+dy_d,c_+dx_d]]+=1
                        P[qimg[r+dy_d,c_+dx_d],qimg[r,c_]]+=1
        total=P.sum()
        if total<1: all_feats.extend([0,0,0,0]); continue
        P/=total; i_arr=np.arange(Ng).reshape(-1,1); j_arr=np.arange(Ng).reshape(1,-1)
        contrast=np.sum(P*(i_arr-j_arr)**2); homogeneity=np.sum(P/(1+(i_arr-j_arr)**2))
        asm=np.sum(P**2); mu_i=np.sum(i_arr*P); mu_j=np.sum(j_arr*P)
        std_i=np.sqrt(np.sum(P*(i_arr-mu_i)**2)); std_j=np.sqrt(np.sum(P*(j_arr-mu_j)**2))
        corr=np.sum(P*(i_arr-mu_i)*(j_arr-mu_j))/(std_i*std_j) if std_i>1e-12 and std_j>1e-12 else 0.0
        all_feats.extend([contrast,homogeneity,asm,corr])
    return np.array(all_feats), _glcm_names(distances)


def _glcm_names(distances=None):
    if distances is None: distances=[1]
    return [f"glcm_d{d}_{f}" for d in distances for f in ["contrast","homogeneity","asm","correlation"]]


def compute_patch_shape(img, mask, threshold_sd=1.0):
    from scipy.spatial import ConvexHull
    vals = img[mask]
    if vals.size < 2: return np.zeros(8), _patch_shape_names()
    mu=vals.mean(); sd=vals.std()
    if sd < 1e-12: return np.zeros(8), _patch_shape_names()
    results=[]
    for sign in [1,-1]:
        thresh_mask = mask & (img>mu+threshold_sd*sd if sign==1 else img<mu-threshold_sd*sd)
        labeled,n_patches = ndimage.label(thresh_mask)
        if n_patches<1: results.extend([0,0,0,0]); continue
        sizes=ndimage.sum(thresh_mask,labeled,range(1,n_patches+1))
        largest_id=np.argmax(sizes)+1; patch_binary=(labeled==largest_id)
        area=patch_binary.sum()
        eroded=ndimage.binary_erosion(patch_binary,structure=np.ones((3,3)))
        perimeter=max(int(patch_binary.sum()-eroded.sum()),1)
        compactness=(4.0*np.pi*area)/(perimeter**2)
        ys,xs=np.where(patch_binary)
        if len(ys)<3: eccentricity=0.0; solidity=1.0
        else:
            cy,cx=ys.mean(),xs.mean(); mu20=np.mean((ys-cy)**2); mu02=np.mean((xs-cx)**2)
            mu11=np.mean((ys-cy)*(xs-cx))
            common=np.sqrt((mu20-mu02)**2+4*mu11**2)
            lam1=(mu20+mu02+common)/2; lam2=(mu20+mu02-common)/2
            eccentricity=np.sqrt(max(0,1-lam2/lam1)) if lam1>1e-12 else 0.0
            try:
                hull=ConvexHull(np.column_stack((xs,ys)))
                solidity=area/hull.volume if hull.volume>0 else 1.0
            except Exception: solidity=1.0
        results.extend([compactness,eccentricity,solidity,perimeter/area])
    return np.array(results), _patch_shape_names()


def _patch_shape_names():
    out=[]
    for p in ["pos","neg"]:
        out+=[f"shape_{p}_compactness",f"shape_{p}_eccentricity",f"shape_{p}_solidity",f"shape_{p}_perimeter_area_ratio"]
    return out


BASE_PROPERTIES = ["k_d_hydrophobicity","w_w_hydrophobicity","stickiness","electrostatics","SAP","circular_variance"]
PREFIXES        = ["","exposed_","pos_","neg_","cdr_","cdr3_"]


def parse_channel_name(ch_name):
    for prefix in sorted(PREFIXES, key=len, reverse=True):
        if prefix and ch_name.startswith(prefix):
            base = ch_name[len(prefix):]
            if base in BASE_PROPERTIES: return prefix, base
    if ch_name in BASE_PROPERTIES: return "", ch_name
    return None, None


def compute_cross_channel_pair(img_a, img_b, mask_a, mask_b, threshold_sd=1.0):
    both_valid = mask_a & mask_b; va=img_a[both_valid]; vb=img_b[both_valid]
    if va.size < 5: return np.zeros(5)
    pearson = np.corrcoef(va,vb)[0,1] if va.std()>1e-12 and vb.std()>1e-12 else 0.0
    mu_a,sd_a=va.mean(),va.std(); mu_b,sd_b=vb.mean(),vb.std(); n_valid=both_valid.sum()
    if sd_a>1e-12 and sd_b>1e-12:
        hi_a=img_a>mu_a+threshold_sd*sd_a; lo_a=img_a<mu_a-threshold_sd*sd_a
        hi_b=img_b>mu_b+threshold_sd*sd_b; lo_b=img_b<mu_b-threshold_sd*sd_b
        colocal_hi=(both_valid&hi_a&hi_b).sum()/n_valid
        colocal_lo=(both_valid&lo_a&lo_b).sum()/n_valid
        colocal_hi_lo=(both_valid&hi_a&lo_b).sum()/n_valid
        colocal_lo_hi=(both_valid&lo_a&hi_b).sum()/n_valid
    else:
        colocal_hi=colocal_lo=colocal_hi_lo=colocal_lo_hi=0.0
    return np.array([pearson,colocal_hi,colocal_lo,colocal_hi_lo,colocal_lo_hi])


FEATURE_SETS = OrderedDict([
    ("basic_stats",      compute_basic_stats),
    ("fos",              compute_fos),
    ("glcm",             compute_glcm),
    ("glszm",            compute_glszm),
    ("ngtdm",            compute_ngtdm),
    ("patch_components", compute_patch_features),
    ("patch_shape",      compute_patch_shape),
    ("spatial_conc",     compute_spatial_concentration),
    ("moran_i",          compute_moran_i),
    ("gradient_mag",     compute_gradient_features),
    ("centroid_disp",    compute_centroid_dispersion),
])


def extract_all_features(npz_path, Ng=16, threshold_sd=1.0):
    data         = np.load(npz_path, allow_pickle=True)
    X            = data["X"]
    channel_names = list(data["channel_names"])
    sample_ids   = data["ids"]
    n_samples, H, W, n_channels = X.shape

    feature_matrices    = {}
    feature_names_dict  = {}

    for ch_idx in range(n_channels):
        ch_name = channel_names[ch_idx]
        print(f"\n=== Channel {ch_idx}: {ch_name} ===")
        for fs_name, fs_func in FEATURE_SETS.items():
            print(f"  {fs_name}...", end=" ", flush=True)
            all_feats=[]; names=None
            for s in range(n_samples):
                img = X[s,:,:,ch_idx]; valid_mask = ~np.isnan(img)
                if fs_name in ("glcm","glszm"):    feats,names=fs_func(img,valid_mask,Ng=Ng)
                elif fs_name == "ngtdm":           feats,names=fs_func(img,valid_mask,Ng=Ng)
                elif fs_name in ("patch_components","patch_shape","centroid_disp"):
                                                   feats,names=fs_func(img,valid_mask,threshold_sd=threshold_sd)
                else:                              feats,names=fs_func(img,valid_mask)
                all_feats.append(feats)
            mat = np.nan_to_num(np.array(all_feats), nan=0.0, posinf=0.0, neginf=0.0)
            feature_matrices[(ch_idx,fs_name)]   = mat
            feature_names_dict[(ch_idx,fs_name)] = names
            print(f"shape={mat.shape}")

    print("\n=== Cross-channel features ===")
    prefix_groups={}
    for ci,cn in enumerate(channel_names):
        prefix,base = parse_channel_name(cn)
        if base is None: continue
        prefix_groups.setdefault(prefix,{})[base]=ci

    for ch_idx,ch_name in enumerate(channel_names):
        prefix,base = parse_channel_name(ch_name)
        if base is None: continue
        for other_base,other_idx in sorted(prefix_groups.get(prefix,{}).items()):
            if other_base == base: continue
            fs_name = f"xchan_x_{other_base}"
            print(f"  {ch_name} -> {fs_name}...", end=" ", flush=True)
            all_feats=[]
            for s in range(n_samples):
                img_a=X[s,:,:,ch_idx]; img_b=X[s,:,:,other_idx]
                feats=compute_cross_channel_pair(img_a,img_b,~np.isnan(img_a),~np.isnan(img_b),threshold_sd)
                all_feats.append(feats)
            mat = np.nan_to_num(np.array(all_feats), nan=0.0, posinf=0.0, neginf=0.0)
            feature_matrices[(ch_idx,fs_name)]   = mat
            feature_names_dict[(ch_idx,fs_name)] = ["xchan_pearson","xchan_colocal_hi","xchan_colocal_lo",
                                                     "xchan_colocal_hi_lo","xchan_colocal_lo_hi"]
            print(f"shape={mat.shape}")

    return feature_matrices, feature_names_dict, channel_names, sample_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path",    required=True)
    parser.add_argument("--output_path",   required=True)
    parser.add_argument("--Ng",            type=int,   default=16)
    parser.add_argument("--threshold_sd",  type=float, default=1.0)
    args = parser.parse_args()

    in_path  = Path(args.input_path)
    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        sys.exit(f"[ERROR] Input not found: {in_path}")

    try:
        feature_matrices, feature_names_dict, channel_names, sample_ids = extract_all_features(
            str(in_path), Ng=args.Ng, threshold_sd=args.threshold_sd
        )

        save_dict = {"sample_ids": sample_ids, "channel_names": np.array(channel_names)}
        all_feature_names = []
        for (ch_idx, fs_name), mat in feature_matrices.items():
            ch_name   = channel_names[ch_idx]
            save_dict[f"X_{ch_name}_{fs_name}"]     = mat
            feat_names = feature_names_dict[(ch_idx, fs_name)]
            save_dict[f"names_{ch_name}_{fs_name}"] = np.array(feat_names)
            for fn in feat_names:
                all_feature_names.append(f"{ch_name}__{fs_name}__{fn}")
        save_dict["all_feature_names"] = np.array(all_feature_names)

        np.savez(str(out_path), **save_dict)
        print(f"\nSaved to {out_path}")
        print(f"Total features: {len(all_feature_names)}")
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
