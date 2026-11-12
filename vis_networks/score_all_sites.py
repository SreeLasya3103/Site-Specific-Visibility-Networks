import argparse
import csv
import os

import numpy as np


#scoring
def score(args, npz_path):
    import torch
    from copy import deepcopy
    from trainpersite import load_config, load_pretrained_model, make_loader, extract_site_id

    cf = load_config()
    transformer = lambda x: x
    if getattr(cf.model_module, "CUSTOM_TRANSFORM", None) is not None:
        transformer = cf.model_module.CUSTOM_TRANSFORM(**cf.transform_params)
    device = "cuda" if cf.cuda and torch.cuda.is_available() else "cpu"
    class_names = cf.dset_module.DsetClass.CLASS_NAMES

    with open(os.path.join(cf.splits_path, "test.csv")) as f:
        pooled_test = [l.strip() for l in f if l.strip()]

    # read the images once and keep them in memory (about 2 GB for 2,030 images)
    loader = make_loader(cf, pooled_test, transformer, batch_size=16, shuffle=False)
    batches, paths, true = [], [], []
    for data, labels, p in loader:
        batches.append(data)
        true.append(torch.argmax(labels, 1))
        paths += list(p)
    true = torch.cat(true).numpy()
    print(f"Pooled test split: {len(paths)} images loaded on {device}")

    base = load_pretrained_model(cf, args.pretrained_path, batches[0][0])
    base.eval()
    with torch.no_grad():
        base(batches[0][:1])          # initialise any lazy layers

    def predict(model):
        model.to(device)
        model.eval()
        out = []
        with torch.inference_mode():
            for data in batches:
                with torch.autocast(device, torch.bfloat16, enabled=cf.use_amp):
                    o = model(data.to(device))
                o = o[0] if isinstance(o, tuple) else o
                out.append(torch.argmax(torch.softmax(o.float(), 1), 1).cpu())
        model.to("cpu")
        return torch.cat(out).numpy().astype(np.int8)

    pooled_pred = predict(deepcopy(base))

    sites = sorted(f[:-3] for f in os.listdir(args.models_dir) if f.endswith(".pt"))
    ft_pred = np.zeros((len(sites), len(paths)), dtype=np.int8)
    for k, s in enumerate(sites):
        model = deepcopy(base)
        sd = torch.load(os.path.join(args.models_dir, f"{s}.pt"), weights_only=True,
                        map_location="cpu")
        model.load_state_dict(sd)
        ft_pred[k] = predict(model)
        if (k + 1) % 25 == 0 or k + 1 == len(sites):
            print(f"  scored {k + 1}/{len(sites)} models")

    np.savez_compressed(
        npz_path,
        paths=np.array(paths), image_sites=np.array([extract_site_id(p) for p in paths]),
        true=true.astype(np.int8), pooled=pooled_pred, ft=ft_pred,
        model_sites=np.array(sites),
        class_values=np.array([float(c) for c in class_names]))
    print(f"Saved predictions -> {npz_path}")


#analysis
def norm(p):
    return str(p).replace("\\", "/").strip()


def metrics(t_cls, p_cls, cv):
    t, p = cv[t_cls], cv[p_cls]
    return {"accuracy_%": 100 * np.mean(t_cls == p_cls),
            "pm2_%": 100 * np.mean(np.abs(t_cls.astype(int) - p_cls.astype(int)) <= 2),
            "MAE": np.mean(np.abs(p - t)),
            "RMSE": np.sqrt(np.mean((p - t) ** 2)),
            "logMAE": np.mean(np.abs(np.log10(p) - np.log10(t)))}


def boot_gain(err_pooled, err_ft, mask, n_boot=10000, seed=42):
    """Mean gain (pooled error - fine-tuned error) over the (model, image) pairs in mask,
    with a 95% CI and two-sided p from resampling the images (as in the thesis)."""
    c = mask.sum(0)                                   # pairs per image
    s = (mask * (err_pooled[None, :] - err_ft)).sum(0)
    keep = c > 0
    c, s = c[keep].astype(float), s[keep]
    gain = s.sum() / c.sum()
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b0 in range(0, n_boot, 500):
        idx = rng.integers(0, len(c), size=(min(500, n_boot - b0), len(c)))
        boots[b0:b0 + len(idx)] = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(boots <= 0), np.mean(boots >= 0)))
    return gain, lo, hi, p


def analyze(args, npz_path):
    z = np.load(npz_path, allow_pickle=False)
    paths = [norm(p) for p in z["paths"]]
    isites, true, pooled, ft = z["image_sites"], z["true"], z["pooled"], z["ft"]
    msites, cv = z["model_sites"], z["class_values"]
    M, N = ft.shape

    # own-site part of each image, from the earlier run
    part, prev = {}, {}
    with open(args.parts, newline="") as f:
        for r in csv.DictReader(f):
            k = norm(r["sample_path"])
            part[k] = part[os.path.basename(k)] = r["persite_part"]
            prev[k] = prev[os.path.basename(k)] = float(r["pred_vis"])
    own_part = np.array([part.get(p, part.get(os.path.basename(p), "")) for p in paths])

    same = msites[:, None] == isites[None, :]                    # model's own site
    seen = same & np.isin(own_part, ["train", "validation"])[None, :]
    unseen = same & (own_part == "test")[None, :]
    other = ~same

    t_v, po_v, ft_v = cv[true], cv[pooled], cv[ft]
    e_po, e_ft = np.abs(po_v - t_v), np.abs(ft_v - t_v)
    l_po = np.abs(np.log10(po_v) - np.log10(t_v))
    l_ft = np.abs(np.log10(ft_v) - np.log10(t_v))

    lines = []
    out = lines.append
    out(f"{M} fine-tuned models x {N} pooled-test images = {M * N:,} (model, image) pairs")

    # checks
    r = metrics(true, pooled, cv)
    out(f"CHECK pooled RMEP on all {N} images: accuracy {r['accuracy_%']:.1f}%, "
        f"MAE {r['MAE']:.3f}, log-MAE {r['logMAE']:.3f}  (Table 6.1: 29.3%, 1.977, 0.205)")
    mi, ii = np.nonzero(same)
    agree = [cv[ft[m, i]] == prev[paths[i]] for m, i in zip(mi, ii) if paths[i] in prev]
    if agree:
        out(f"CHECK own-site predictions identical to the earlier run: "
            f"{100 * np.mean(agree):.1f}% of {len(agree)} images")

    groups = [("all images (each model on all 2,030)", np.ones((M, N), bool)),
              ("other sites' images (never seen by the model)", other),
              ("own site, seen in fine-tuning", seen),
              ("own site, not seen in fine-tuning", unseen)]
    out("")
    out(f"{'group':48s} {'pairs':>8s}  {'pooled acc/MAE':>16s}  {'fine-tuned acc/MAE':>19s}  "
        f"{'MAE gain [95% CI], p':>32s}  {'log-MAE gain [95% CI], p':>32s}")
    for name, g in groups:
        tt = np.broadcast_to(true, (M, N))[g]
        rp = metrics(tt, np.broadcast_to(pooled, (M, N))[g], cv)
        rf = metrics(tt, ft[g], cv)
        mg, mlo, mhi, mp = boot_gain(e_po, e_ft, g)
        lg, llo, lhi, lp = boot_gain(l_po, l_ft, g)
        out(f"{name:48s} {g.sum():8,d}  {rp['accuracy_%']:6.1f}% {rp['MAE']:6.3f}  "
            f"{rf['accuracy_%']:9.1f}% {rf['MAE']:6.3f}   "
            f"{mg:+.3f} [{mlo:+.3f}, {mhi:+.3f}] p={mp:.3f}   "
            f"{lg:+.4f} [{llo:+.4f}, {lhi:+.4f}] p={lp:.3f}")
    out("gain = pooled minus fine-tuned error (positive: fine-tuned is better); CI and p from "
        "10,000 resamples of the images (seed 42)")

    # per model
    rows = []
    for k in range(M):
        o = other[k]
        rows.append({"model_site": msites[k],
                     "own_seen": int(seen[k].sum()), "own_unseen": int(unseen[k].sum()),
                     "acc_all": 100 * np.mean(ft[k] == true), "MAE_all": e_ft[k].mean(),
                     "logMAE_all": l_ft[k].mean(),
                     "MAE_other": e_ft[k][o].mean(), "pooled_MAE_other": e_po[o].mean()})
    mae_all = np.array([r["MAE_all"] for r in rows])
    out("")
    out(f"Per model, MAE on all {N} images: median {np.median(mae_all):.3f} "
        f"(middle half {np.percentile(mae_all, 25):.3f}-{np.percentile(mae_all, 75):.3f}, "
        f"range {mae_all.min():.3f}-{mae_all.max():.3f}); pooled model {e_po.mean():.3f}")
    out(f"Models with lower MAE than the pooled model on all images: "
        f"{int(np.sum(mae_all < e_po.mean()))} of {M}; higher: {int(np.sum(mae_all > e_po.mean()))}")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "per_model_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved -> {args.out_dir}\\summary.txt and per_model_results.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained_path", help="pooled checkpoint the fine-tuning started from")
    ap.add_argument("--models_dir", help="folder with the saved SITE*.pt models")
    ap.add_argument("--parts", required=True,
                    help="pooled_test_predictions.csv of the earlier run")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--analyze_only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    npz_path = os.path.join(args.out_dir, "all_sites_predictions.npz")
    if not args.analyze_only:
        if not (args.pretrained_path and args.models_dir):
            raise SystemExit("--pretrained_path and --models_dir are needed for scoring")
        score(args, npz_path)
    analyze(args, npz_path)


if __name__ == "__main__":
    main()
