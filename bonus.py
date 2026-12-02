"""EECS 700 bonus: independent denoising, flip-TTA and 2048-bit SimHash tests.
The tests target the PROFILE probe condition (img3) by default.
Run Project.py first, then run this script from the same working directory:
    python bonus.py
Or specify paths explicitly (each set may be split across several folders):
    python bonus.py --results . --gallery ./GallerySet ./__GallerySet --probe ./ProbeSet ./__ProbeSet
Choose another condition with --condition (noisy, profile, blurry, occluded, or weakest):
    python bonus.py --condition weakest

Tests (--test): denoising, flip, simhash, flip_simhash, or all (default).
    flip_simhash = flip-TTA features + probe-set mean centering + SimHash (the teammate's method).
SimHash options (simhash and flip_simhash tests):
    --center probe|gallery|none   probe = probe-set mean centering (default); none = original simhash test
    --whiten 256 --whiten_power 0.5   optional PCA whitening fit on the gallery (0 = off, the default)
    --bits 4096                    template length (default 2048)
    --seed 700 1 2 3               one result per seed, to check the delta d' is stable
Examples:
    python bonus.py --test flip_simhash --bits 4096 --seed 700 1 2 3
    python bonus.py --test flip_simhash --reuse_flip --whiten 256 --whiten_power 0.5 --bits 4096
    (--reuse_flip reuses the flip-TTA features saved by the previous run instead of extracting them again)
Dependencies: numpy pandas matplotlib pillow opencv-python insightface onnxruntime.
Original Q7 files are read-only; all new outputs go to bonus_results by default.
"""
import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CONDITIONS = {'img2': 'noisy', 'img3': 'profile', 'img4': 'blurry', 'img5': 'occluded'}
N = 994
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.pgm', '.ppm'}  # same as Project.py (FIX2)


def _path_literal(call):
    """Return Path("...") as a Path, or None if the node is not a literal Path call."""
    if isinstance(call, ast.Call) and call.args:
        try:
            return Path(ast.literal_eval(call.args[0]))
        except (ValueError, TypeError):
            return None
    return None


def project_paths(project):
    """Read literal Path assignments without importing/running Project.py.
    Supports a single Path("...") or a tuple/list of Path("...") per set (two-folder setup)."""
    values = {}
    for node in ast.parse(project.read_text(encoding='utf-8-sig')).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ('galleryset', 'probeset'):
                    if isinstance(node.value, (ast.Tuple, ast.List)):
                        roots = [_path_literal(e) for e in node.value.elts]
                    else:
                        roots = [_path_literal(node.value)]
                    roots = [r for r in roots if r is not None]
                    if roots:
                        values[target.id] = roots
    return values


def load_templates(path):
    df = pd.read_csv(path, dtype={'SubjectID': str, 'ImageID': str})
    labels = (df.SubjectID + '_' + df.ImageID).tolist()
    if len(set(labels)) != len(labels):
        raise ValueError(f'Duplicate labels in {path}')
    data = df.drop(columns=['SubjectID', 'ImageID']).to_numpy(dtype=np.float32)
    if data.shape[1] != 512 or not np.isfinite(data).all():
        raise ValueError(f'Expected finite 512-dimensional templates: {path}')
    return df, labels, data


def hamming(P, G):
    p, g = P.astype(np.float32), G.astype(np.float32)
    return p @ (1-g).T + (1-p) @ g.T  # raw distance, like Project.py


def scores(A, psub, gsub):
    mask = np.asarray(psub)[:, None] == np.asarray(gsub)[None, :]
    if A.shape != (N, N) or not np.all(mask.sum(axis=1) == 1) or not np.all(mask.sum(axis=0) == 1):
        raise ValueError('Expected a 994 x 994 matrix with exactly one genuine match per row and column.')
    gen, imp = A[mask], A[~mask]
    denom = np.sqrt((np.std(gen, dtype=np.float64)**2 + np.std(imp, dtype=np.float64)**2)/2)
    if denom == 0:
        raise ValueError('Undefined d-prime: zero pooled standard deviation')
    return gen, imp, float(abs(gen.mean(dtype=np.float64)-imp.mean(dtype=np.float64))/denom)


def load_baseline(results):
    gm, gl, gf = load_templates(results / 'GallerySet_embedding.csv')
    pm, pl, pf = load_templates(results / 'ProbeSet_embedding.csv')
    if len(gm) != N or len(pm) != 4*N or gm.SubjectID.nunique() != N or not gm.ImageID.eq('img1').all():
        raise ValueError('Baseline must contain 994 gallery and 3976 probe embeddings.')
    # Verify the saved binary files correspond exactly to the original zero-threshold rule.
    for stem, labels, feats in [('GallerySet', gl, gf), ('ProbeSet', pl, pf)]:
        _, bl, bits = load_templates(results / f'{stem}_binary.csv')
        if bl != labels or not np.array_equal(bits, feats >= 0):
            raise ValueError(f'{stem} binary CSV differs from saved embeddings; rerun baseline.')
    base = {}
    for sample, name in CONDITIONS.items():
        idx = np.flatnonzero(pm.ImageID.eq(sample).to_numpy())
        sub = pm.iloc[idx].reset_index(drop=True)
        labels = [pl[i] for i in idx]
        saved = pd.read_csv(results / f'ScoreMatrixImg{sample[3:]}.csv', index_col=0)
        if saved.index.tolist() != labels or saved.columns.tolist() != gl:
            raise ValueError(f'{name}: score matrix labels do not match the baseline templates.')
        A = saved.to_numpy(dtype=np.float32)
        expected = hamming(pf[idx] >= 0, gf >= 0)
        if not np.array_equal(A, expected):
            raise ValueError(f'{name}: saved matrix differs from the binary templates.')
        gen, imp, d = scores(A, sub.SubjectID, gm.SubjectID)
        # Project.py used the diagonal. Only accept a baseline for which that is valid.
        if sub.SubjectID.tolist() != gm.SubjectID.tolist():
            raise ValueError(f'{name}: Project.py diagonal genuine scores are misaligned; fix Q7 before bonus.')
        base[name] = (d, sub, labels, pf[idx])
        print(f'Baseline {name:9s}: d\' = {d:.6f}')
    return gm, gl, gf, base


def image_paths(roots, labels):
    """Find the image file for every label across one or more folders (same rules as Project.py's collect_images)."""
    if not roots:
        raise ValueError('No dataset path found. Use --gallery and --probe.')
    existing = [r for r in roots if r.is_dir()]
    for r in roots:
        if not r.is_dir():
            print(f'Warning: folder not found and skipped: {r}')
    if not existing:
        raise ValueError(f'Invalid dataset path(s): {[str(r) for r in roots]}. Use --gallery and --probe.')
    wanted = set(labels)
    found = {}
    for root in existing:
        for p in root.rglob('*'):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.stem in wanted:
                found.setdefault(p.stem, p)  # keep the first copy if a name is in both folders, like Project.py
    missing = wanted - found.keys()
    if missing:
        raise ValueError(f'{len(missing)} images missing under {[str(r) for r in existing]}; example: {sorted(missing)[0]}')
    return [found[l] for l in labels]


def unit(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError('Invalid embedding')
    return v / norm


def extract_modified(paths, model, method, original):
    import cv2
    from PIL import Image
    from insightface.utils import face_align
    rec = model.models['recognition']
    features = []
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            img = np.array(im.convert('RGB'))[:, :, ::-1].copy()
        if method == 'denoising':
            # Mild colored non-local means denoising; same settings on gallery and probe.
            img = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)
        # Same detection steps as Project.py (FIX3), so no template is dropped:
        # 1) detect; 2) if no face, pad with a black border and detect again; 3) if still none, use the whole image resized to 112 x 112.
        used = img
        faces = model.get(used)
        if not faces:
            pad = int(0.4 * max(img.shape[:2]))
            used = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode='constant')
            faces = model.get(used)
        if faces:
            face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
            crop = face_align.norm_crop(used, landmark=face.kps, image_size=112)
        else:
            face = None
            crop = np.array(Image.fromarray(img).resize((112, 112), Image.BILINEAR))  # identical to Project.py's fallback
        if method == 'flip':
            # Flip the aligned face; average with the original cached features from Project.py.
            flipped = unit(rec.get_feat(cv2.flip(crop, 1)))
            feat = unit(original[i] + flipped)
        else:
            feat = face.normed_embedding if face is not None else unit(rec.get_feat(crop))
        features.append(feat)
        if (i+1) % 100 == 0 or i+1 == len(paths):
            print(f'  {method}: {i+1}/{len(paths)} images', flush=True)
    return np.asarray(features, dtype=np.float32)


def simhash_bits(gfeat, pfeat, center, whiten, whiten_power, bits, seed):
    """Random-hyperplane (SimHash) binary templates, with the optional steps from the teammate's version.
    center: 'none'    -> no centering (the original simhash test)
            'gallery' -> gallery AND probes centered on the gallery mean
            'probe'   -> gallery centered on the gallery mean, probes centered on their OWN mean
                         (probe-set mean centering; removes the shift that a probe condition such as profile
                          adds to every probe embedding; uses no subject IDs)
    whiten: >0 = PCA-whiten to this many dims, fit on the gallery only; whiten_power 1 = full, 0.5 = partial."""
    gfeat = np.asarray(gfeat, dtype=np.float32)
    pfeat = np.asarray(pfeat, dtype=np.float32)
    if center == 'none':
        gz, pz = gfeat, pfeat
    else:
        mu = gfeat.mean(axis=0)
        gz = gfeat - mu
        pz = pfeat - (pfeat.mean(axis=0) if center == 'probe' else mu)
    if whiten > 0:
        evals, evecs = np.linalg.eigh(np.cov(gz, rowvar=False))
        top = np.argsort(evals)[::-1][:min(whiten, gz.shape[1])]
        T = (evecs[:, top] * (evals[top] + 1e-6) ** (-whiten_power / 2)).astype(np.float32)
        gz, pz = gz @ T, pz @ T
    W = np.random.default_rng(seed).standard_normal((gz.shape[1], bits)).astype(np.float32)
    return gz @ W > 0, pz @ W > 0


def save_test(out, name, gb, pb, gm, pm, gl, pl, baseline):
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    A = hamming(pb, gb)
    gen, imp, d = scores(A, pm.SubjectID, gm.SubjectID)
    for stem, meta, bits in [('GallerySet', gm, gb), ('ProbeSet', pm, pb)]:
        df = pd.DataFrame(bits.astype(np.uint8), columns=range(1, bits.shape[1]+1))
        df.insert(0, 'ImageID', meta.ImageID.to_numpy())
        df.insert(0, 'SubjectID', meta.SubjectID.to_numpy())
        df.to_csv(folder / f'{stem}_binary.csv', index=False)
    pd.DataFrame(A.astype(np.int32), index=pl, columns=gl).to_csv(folder / 'score_matrix.csv')
    bins = np.linspace(min(gen.min(), imp.min())-.5, max(gen.max(), imp.max())+.5, 51)
    plt.figure(figsize=(8, 5))
    plt.hist(gen, bins=bins, density=True, alpha=.6, label='Genuine scores')
    plt.hist(imp, bins=bins, density=True, alpha=.6, label='Impostor scores')
    plt.xlabel('Hamming distance (bit differences)')
    plt.ylabel('Probability density')
    plt.title(f'{name}: d\' = {d:.4f}')
    plt.legend(); plt.tight_layout()
    plt.savefig(folder / 'distribution.png', dpi=180); plt.close()
    delta = d - baseline
    print(f'{name}: d\'={d:.6f}, change={delta:+.6f}')
    return {'method': name, 'bits': gb.shape[1], 'baseline_d_prime': baseline,
            'revised_d_prime': d, 'delta_d_prime': delta, 'bonus_threshold_met': delta > 1.5, 'status': 'ok'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project', type=Path, default=Path(__file__).with_name('Project.py'))
    ap.add_argument('--results', type=Path, default=Path.cwd(), help='Directory of original Project.py CSV outputs')
    ap.add_argument('--gallery', type=Path, nargs='+', help='One or more GallerySet folders')
    ap.add_argument('--probe', type=Path, nargs='+', help='One or more ProbeSet folders')
    ap.add_argument('--out', type=Path, default=Path('bonus_results'))
    ap.add_argument('--test', choices=['all', 'denoising', 'flip', 'simhash', 'flip_simhash'], default='all',
                    help='flip_simhash = flip-TTA features + SimHash (the teammate\'s combination)')
    ap.add_argument('--condition', choices=list(CONDITIONS.values()) + ['weakest'], default='profile',
                    help='Probe condition to improve (default: profile)')
    # SimHash settings (used by the simhash and flip_simhash tests)
    ap.add_argument('--center', choices=['none', 'gallery', 'probe'], default='probe',
                    help="none = original simhash test; gallery = center both sets on the gallery mean; "
                         "probe = probe-set mean centering (default, teammate's --center_probe)")
    ap.add_argument('--whiten', type=int, default=0, help='PCA-whiten to this many dims (fit on gallery) before hashing; 0 = off')
    ap.add_argument('--whiten_power', type=float, default=1.0, help='1 = full whitening, 0.5 = partial (only used with --whiten > 0)')
    ap.add_argument('--bits', type=int, default=2048, help='SimHash template length in bits')
    ap.add_argument('--seed', type=int, nargs='+', default=[700],
                    help='Random seed(s) for the hyperplanes; give several (e.g. --seed 700 1 2 3) to check stability')
    ap.add_argument('--reuse_flip', action='store_true',
                    help='Reuse flip-TTA features saved by an earlier run (flip_features_<condition>.npz in --out)')
    args = ap.parse_args()
    if args.out.resolve() == args.results.resolve():
        ap.error('Choose an output directory separate from the baseline results.')
    gm, gl, gf, base = load_baseline(args.results)
    weakest = min(base, key=lambda k: base[k][0])
    target = weakest if args.condition == 'weakest' else args.condition
    baseline, pm, pl, pf = base[target]
    print(f'Weakest in Q7: {weakest}; target condition: {target}; baseline d\' = {baseline:.6f}')
    if target != weakest:
        print(f'Note: the bonus rules ask for the weakest condition from Q7 ({weakest}); this run targets {target}.')
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{'condition': k, 'd_prime': v[0]} for k,v in base.items()]).to_csv(args.out / 'baseline_d_prime.csv', index=False)
    tests = ['denoising', 'flip', 'simhash', 'flip_simhash'] if args.test == 'all' else [args.test]
    comparison = args.out / 'comparison.csv'
    rows = []
    if args.test != 'all' and comparison.exists():
        prior = pd.read_csv(comparison)
        if {'condition', 'baseline_d_prime', 'method'}.issubset(prior.columns):
            base_method = prior.method.astype(str).str.split('_seed').str[0]
            keep = prior.condition.eq(target) & np.isclose(prior.baseline_d_prime, baseline, rtol=0, atol=1e-10) & ~base_method.isin(tests)
            rows = prior.loc[keep].to_dict('records')
    hash_settings = (f"center={args.center}, whiten={args.whiten}"
                     + (f" (power {args.whiten_power})" if args.whiten > 0 else "") + f", bits={args.bits}")
    model = None
    flip_cache = args.out / f'flip_features_{target}.npz'
    flip_feats = None  # (gallery, probe) flip-TTA features, shared by the flip and flip_simhash tests

    def get_model_and_paths():
        nonlocal model
        if model is None:
            paths = project_paths(args.project) if args.project.exists() else {}
            get_model_and_paths.gp = image_paths(args.gallery or paths.get('galleryset'), gl)
            get_model_and_paths.pp = image_paths(args.probe or paths.get('probeset'), pl)
            from insightface.app import FaceAnalysis
            model = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'],
                                 allowed_modules=['detection', 'recognition'])  # same embeddings, faster
            model.prepare(ctx_id=-1)  # same as Project.py
        return model, get_model_and_paths.gp, get_model_and_paths.pp

    def get_flip_features():
        nonlocal flip_feats
        if flip_feats is None:
            if args.reuse_flip and flip_cache.exists():
                z = np.load(flip_cache, allow_pickle=False)
                if list(z['gl']) == gl and list(z['pl']) == pl:
                    flip_feats = (z['g'], z['p'])
                    print(f'Loaded cached flip-TTA features from {flip_cache}')
            if flip_feats is None:
                m, gp, pp = get_model_and_paths()
                flip_feats = (extract_modified(gp, m, 'flip', gf), extract_modified(pp, m, 'flip', pf))
                np.savez(flip_cache, g=flip_feats[0], p=flip_feats[1], gl=np.array(gl), pl=np.array(pl))
        return flip_feats

    for method in tests:
        # simhash and flip_simhash run once per seed; the other tests run once.
        runs = [(s, f'{method}_seed{s}' if len(args.seed) > 1 else method) for s in args.seed] \
            if method in ('simhash', 'flip_simhash') else [(None, method)]
        for seed, name in runs:
            try:
                if method == 'simhash':
                    # SimHash on the original Project.py features (no denoising, no flip).
                    gb, pb = simhash_bits(gf, pf, args.center, args.whiten, args.whiten_power, args.bits, seed)
                elif method == 'flip_simhash':
                    # Teammate's combination: flip-TTA features (with padded re-detection) + centering + SimHash.
                    g2, p2 = get_flip_features()
                    gb, pb = simhash_bits(g2, p2, args.center, args.whiten, args.whiten_power, args.bits, seed)
                elif method == 'flip':
                    g2, p2 = get_flip_features()
                    gb, pb = g2 >= 0, p2 >= 0
                else:
                    m, gp, pp = get_model_and_paths()
                    g2 = extract_modified(gp, m, method, gf)
                    p2 = extract_modified(pp, m, method, pf)
                    gb, pb = g2 >= 0, p2 >= 0
                rows.append(save_test(args.out, name, gb, pb, gm, pm, gl, pl, baseline))
                if method in ('simhash', 'flip_simhash'):
                    rows[-1]['settings'] = f'{hash_settings}, seed={seed}'
            except Exception as e:
                print(f'{name} FAILED: {e}')
                rows.append({'method': name, 'baseline_d_prime': baseline, 'status': f'failed: {e}'})
            rows[-1]['condition'] = target
            pd.DataFrame(rows).to_csv(args.out / 'comparison.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    if any(r['status'] != 'ok' for r in rows):
        print('One or more experiments failed; see comparison.csv.')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())